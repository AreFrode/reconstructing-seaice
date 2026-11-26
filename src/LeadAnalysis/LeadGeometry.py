import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import collections
import skimage
import glob
import netCDF4
import cmocean
import datetime
import os
import numpy as np

from scipy import ndimage
from matplotlib import pyplot as plt, colors as mcolors
from cartopy import crs as ccrs
from tqdm import tqdm

from config.paths import PATH_INFERENCE, NSIDC_DATA_ROOT, PATH_LEADS, NSIDC_PAIRED_DATA_HR, NOWWIND_INFERENCE
from SIC_Retrievals.nasateam import nasateam_sic



def post_process_tic(TIC):
        binary_tic = (TIC > 0.01).astype(int)

        # skimage label does appear to ignore masked arrays
        labeled_leads = skimage.measure.label(binary_tic.filled(0), background = 0, connectivity = 2)

        lead_idx, counts = np.unique(labeled_leads, return_counts = True)

        single_pixel_leads = lead_idx[counts == 1]

        # Removal of isolated pixels
        masked_labeled_leads = labeled_leads.copy()
        masked_labeled_leads[np.isin(labeled_leads, single_pixel_leads)] = 0

        return masked_labeled_leads, np.unique(masked_labeled_leads)

def detect_lead_orientation(lead):
    lead = lead[:, [1, 0]]
    centered = lead - lead.mean(axis = 0)

    _, _, vt = np.linalg.svd(centered, full_matrices = False)
    return np.arctan2(vt[0, 1], vt[0, 0])


def is_center_pixel(lead):
    left = np.zeros_like(lead, dtype = bool)
    down = np.zeros_like(lead, dtype = bool)
    downleft = np.zeros_like(lead, dtype = bool)

    is_center = (lead == 1)

    left[:, 1:] = lead[:, :-1] == 1
    down[:-1, :] = lead[1:, :] == 1
    downleft[:-1, 1:] = lead[1:, :-1] == 1

    valid = is_center & left & down & downleft

    out = np.where(valid, 1, 0)
    return out


def calculate_lead_width(labeled_leads, lead_id):
    lead_mask = (labeled_leads == lead_id).astype(int)

    # Gather all coordinates belonging to target lead id
    lead_pixels = np.argwhere(lead_mask == 1)
    theta = detect_lead_orientation(lead_pixels)


    lead_pixels_xy = lead_pixels[:, [1, 0]]
    length_proj = lead_pixels_xy @ np.array([np.cos(theta), np.sin(theta)])

    # exclude end points of lead
    end_mask = (length_proj == length_proj.min()) | (length_proj == length_proj.max())

    lead_mask_interior = lead_mask.copy()
    lead_mask_interior[tuple(lead_pixels[end_mask].T)] = 0

    center_pixels = np.argwhere(is_center_pixel(lead_mask_interior) == 1)

    if center_pixels.size == 0:
        return 1, lead_mask.sum()

    rows = lead_pixels[:, 0]
    cols = lead_pixels[:, 1]

    crows = center_pixels[:, 0]
    ccols = center_pixels[:, 1]


    short_spans = []

    for r, c in zip(crows, ccols):
        same_row_cols = cols[rows == r]
        x_span = int(same_row_cols.max() - same_row_cols.min() + 1)

        same_col_rows = rows[cols == c]
        y_span = int(same_col_rows.max() - same_col_rows.min() + 1)

        short_spans.append(min(x_span, y_span))

    return collections.Counter(short_spans).most_common(1)[0][0], lead_mask.sum()

def compute_metrics(TIC, masked_labeled_leads, sic, region_mask=None):
    """
    Compute daily lead metrics. Following Lin2022 and Ivanova2016
    """
    PIXEL_SIZE_KM = 6.25

    if region_mask is not None:
        regional_leads = np.where(region_mask, masked_labeled_leads, 0)
        regional_sic = np.ma.masked_where(~region_mask, sic)
    else:
        regional_leads = masked_labeled_leads
        regional_sic = sic

    lead_idx = np.unique(regional_leads)
    lead_idx = lead_idx[lead_idx > 0]

    lead_pixel_count = int(np.sum(regional_leads > 0))
    total_valid = int((regional_sic > 90).sum())

    if total_valid == 0 or lead_pixel_count == 0:
        return None

    lead_fraction = lead_pixel_count / total_valid

    lengths_by_width = {}
    total_N = 0

    for idx in lead_idx:
        w_px, N = calculate_lead_width(regional_leads, idx)
        lengths_by_width[w_px] = lengths_by_width.get(w_px, 0) + N
        total_N += N

    lengths_by_width_km = {
        w: (PIXEL_SIZE_KM * cnt) / w for w, cnt in lengths_by_width.items()
    }

    total_length_km = sum(lengths_by_width_km.values())
    total_lead_area_km2 = (PIXEL_SIZE_KM ** 2 * total_N)
    mean_width_km =  total_lead_area_km2 / total_length_km
    
    tic_regional = TIC.copy()
    tic_regional.mask = np.ma.getmaskarray(TIC).copy()
    tic_regional.mask |= (regional_leads == 0)
    if region_mask is not None:
        tic_regional.mask |= ~region_mask

    tic_hist, _ = np.histogram(tic_regional.compressed(), bins = np.linspace(0, 1, 20 + 1))
    tic_hist = tic_hist / lead_pixel_count

    return {
        "lead_fraction":   float(lead_fraction),
        "total_length_km": float(total_length_km),
        "total_lead_area_km2": float(total_lead_area_km2),
        "mean_width_km":   float(mean_width_km),
        "n_leads":         int(len(lead_idx)),
        "tic_histogram":   tic_hist
    }

def open_store(weights, sensor_label, year, member = None):
    path = f"{PATH_LEADS}/results/{weights}/{sensor_label}"
    os.makedirs(path, exist_ok=True)

    print(f"{member=}")
    fname = f"{year}_{member}_lead_metrics.nc" if member is not None else f"{year}_lead_metrics.nc"

    print(f"{fname=}")

    fpath = pathlib.Path(f"{path}/{fname}")

    if fpath.exists():
        return netCDF4.Dataset(str(fpath), "a")

    nc = netCDF4.Dataset(str(fpath), "w")
    nc.sensor_label = sensor_label
    nc.created = datetime.datetime.utcnow().isoformat()

    nc.createDimension("time", None)
    nc.createDimension("sea_ice_region", 13) # 0 = all, 1-8=NSIDC regions
    nc.createDimension("tic_bin", 20)

    t = nc.createVariable("time", "f8", ("time",))
    t.units = "days since 1970-01-01 00:00:00"
    t.calendar = "proleptic_gregorian"

    region = nc.createVariable("sea_ice_region", "i4", ("sea_ice_region",))
    region[:] = np.arange(13)
    region.long_name = "Sea ice region index; 0 = all regions, 1-12 = NSIDC 0780 regions: 1 - Central Arctic, 2 - Beaufort Sea, 3 - Chukchi Sea, 4 - East Siberian Sea, 5 - Laptev Sea, 6 - Kara Sea, 7 - Barents Sea, 8 - Fram Strait, 9 - Baffin and Labrador Sea, 10 - Gulf of St. Lawrence, 11 - Hudson Bay, 12 - Canadian Archipelago"

    for name in ("lead_fraction", "total_length_km", "total_lead_area_km2", "mean_width_km"):
        v = nc.createVariable(name, "f4", ("time", "sea_ice_region"), fill_value = np.nan)
        v.units = "1" if name == "lead_fraction" else "km"

    nc.createVariable("n_leads", "i4", ("time", "sea_ice_region"), fill_value = -1)
    nc.createVariable("tic_histogram", "f4", ("time", "sea_ice_region", "tic_bin"), fill_value = -1)

    be           = nc.createVariable("tic_bin_names", "f4", ("tic_bin",))
    be[:]        = np.linspace(0.0, 1.0, 20 + 1)[:-1]
    be.long_name = "left edge of each 5 % TIC histogram bin"
    be.units     = "1"

    return nc


def get_stored_dates(nc):
    times = netCDF4.num2date(
        nc.variables["time"][:],
        nc.variables["time"].units,
        nc.variables["time"].calendar,
    )
    return {datetime.date(t.year, t.month, t.day) for t in times}


def store_daily_metrics(nc, date, metrics_by_region):
    t_var = nc.variables["time"]
    idx = len(t_var)
    t_var[idx] = netCDF4.date2num(
        datetime.datetime(date.year, date.month, date.day),
        t_var.units, t_var.calendar,
    )

    for r, metrics in enumerate(metrics_by_region):
        if metrics is None:
            continue

        nc.variables["lead_fraction"][idx, r] = metrics["lead_fraction"]
        nc.variables["total_length_km"][idx, r] = metrics["total_length_km"]
        nc.variables["total_lead_area_km2"][idx, r] = metrics["total_lead_area_km2"]
        nc.variables["mean_width_km"][idx, r] = metrics["mean_width_km"]
        nc.variables["n_leads"][idx, r] = metrics["n_leads"]
        nc.variables["tic_histogram"][idx, r, :] = metrics["tic_histogram"]

    nc.sync()


def _load_amsr(nc, regridder, lsmask, member = 0):
    tb19v = regridder(nc.variables['amsr_tb19v'][:].filled(np.nan))
    tb19h = regridder(nc.variables['amsr_tb19h'][:].filled(np.nan))
    tb23v = regridder(nc.variables['amsr_tb23v'][:].filled(np.nan))
    tb37v = regridder(nc.variables['amsr_tb37v'][:].filled(np.nan))
    tb89v = np.ma.masked_where(lsmask == 1, nc.variables['amsr_tb89v'][:])

    return tb19v, tb19h, tb23v, tb37v, tb89v

def _load_sr(nc, regridder, lsmask, member = 0):
    tb19v = regridder(nc.variables['sr_tb19v'][member, :].filled(np.nan))
    tb19h = regridder(nc.variables['sr_tb19h'][member, :].filled(np.nan))
    tb23v = regridder(nc.variables['sr_tb23v'][member, :].filled(np.nan))
    tb37v = regridder(nc.variables['sr_tb37v'][member, :].filled(np.nan))
    tb89v = np.ma.masked_where(lsmask == 1, nc.variables['sr_tb89v'][member, :])

    return tb19v, tb19h, tb23v, tb37v, tb89v

def _load_ensmean(nc, regridder, lsmask, member = 0):
    tb19v = regridder(np.nanmean(nc.variables['sr_tb19v'][:].filled(np.nan), axis = 0))
    tb19h = regridder(np.nanmean(nc.variables['sr_tb19h'][:].filled(np.nan), axis = 0))
    tb23v = regridder(np.nanmean(nc.variables['sr_tb23v'][:].filled(np.nan), axis = 0))
    tb37v = regridder(np.nanmean(nc.variables['sr_tb37v'][:].filled(np.nan), axis = 0))
    tb89v = np.ma.masked_where(lsmask == 1, np.ma.mean(nc.variables['sr_tb89v'][:], axis = 0))

    return tb19v, tb19h, tb23v, tb37v, tb89v

def _load_det(nc, regridder, lsmask, member = 0):
    tb19v = regridder(nc.variables['sr_tb19v'][:].filled(np.nan))
    tb19h = regridder(nc.variables['sr_tb19h'][:].filled(np.nan))
    tb23v = regridder(nc.variables['sr_tb23v'][:].filled(np.nan))
    tb37v = regridder(nc.variables['sr_tb37v'][:].filled(np.nan))
    tb89v = np.ma.masked_where(lsmask == 1, nc.variables['sr_tb89v'][:])

    return tb19v, tb19h, tb23v, tb37v, tb89v


LOADERS = {
    "amsr": _load_amsr,
    "sr": _load_sr,
    "ensmean": _load_ensmean,
    "det": _load_det,
}

PATH_OUTPUT = {
    "digitalseaice": PATH_INFERENCE,
    "nowwind": NOWWIND_INFERENCE,
}


def main():
    from DetectLeads import calculate_TIC, get_regridder

    weights = sys.argv[1]
    mode = weights[-20:-9]

    sensor_label = sys.argv[3]
    loader = LOADERS[sensor_label]

    year = sys.argv[4]
    member = int(sys.argv[5])

    training_period = int(sys.argv[6])

    if not training_period:
        PATH_DATA = f"{PATH_OUTPUT[sys.argv[2]]}/predictions/{mode}/{weights}"

        files = sorted(glob.glob(f"{PATH_DATA}/{year}/**/**/*.nc"))

    else:
        PATH_DATA = NSIDC_PAIRED_DATA_HR
        files = sorted(glob.glob(f"{PATH_DATA}/{year}/**/*.nc"))

    exclude_months = {"05", "06", "07", "08", "09", "10"}

    files = [
        f for f in files
        if os.path.relpath(f, f"{PATH_DATA}/{year}").split(os.sep)[0] not in exclude_months
    ]

    regridder = get_regridder(sorted(glob.glob(f"{PATH_OUTPUT[sys.argv[2]]}/predictions/{mode}/{weights}/2003/**/**/*.nc"))[0])

    with netCDF4.Dataset(f"{NSIDC_DATA_ROOT}/NSIDC-0780_SeaIceRegions_PS-N6.25km_v1.0.nc", 'r') as nc_land:
        lsmask = np.where(nc_land.variables["sea_ice_region_surface_mask"][:] >= 30, 1, 0)
        seaiceregion = np.where((nc_land.variables['sea_ice_region'][:] >= 1) & (nc_land.variables['sea_ice_region'][:] <= 12), nc_land.variables['sea_ice_region'][:], 0)

        # Dilated lsmask to remove coastal margins
        dilated_lsmask = ndimage.binary_dilation(lsmask, iterations = 2)

    if sensor_label == 'amsr':
        store = open_store(weights, sensor_label, year)

    else:
        store = open_store(weights, sensor_label, year, member)

    existing_data = get_stored_dates(store)

    prog_bar = tqdm(files)

    for f in prog_bar:
        yyyy = int(f[-13:-9])
        mm = int(f[-9:-7])
        dd = int(f[-7:-5])

        file_date = datetime.date(yyyy, mm, dd)

        if file_date in existing_data:
            continue
        prog_bar.set_description_str(file_date.strftime("%Y%m%d"))

        with netCDF4.Dataset(f, "r") as nc:
            tb19v, tb19h, tb23v, tb37v, tb89v = loader(nc, regridder, lsmask, member = member)

        sic = np.ma.masked_where(np.logical_or(seaiceregion == 0, dilated_lsmask == 1), nasateam_sic(tb19v, tb19h, tb23v, tb37v, "AMSR"))

        TIC = calculate_TIC(tb89v, tb19v,sic)

        # Lead fraction filtering
        masked_labeled_leads, lead_idx = post_process_tic(TIC)

        metrics_by_region = []

        metrics_by_region.append(compute_metrics(TIC, masked_labeled_leads, sic))

        for r in range(1, 13):
            region_mask = (seaiceregion == r)
            metrics_by_region.append(
                compute_metrics(TIC, masked_labeled_leads, sic, region_mask = region_mask)
            )

        store_daily_metrics(store, file_date, metrics_by_region)

    store.close()


    '''
    # Use Li2022 Fig. 2 as test
    example_mask = np.zeros((20, 20), dtype = int)
    # LN1
    example_mask[10, 14:17] = 1
    example_mask[11, 13:16] = 1
    example_mask[12, 12:15] = 1
    example_mask[13, 11:14] = 1
    example_mask[14, 10:13] = 1
    example_mask[15:17, 9:12] = 1
    # LN2
    example_mask[13:19, 5:7] = 2
    # LN3
    example_mask[9:11, 4] = 3
    example_mask[11, 3] = 3
    example_mask[12, 2] = 3
    example_mask[13, 1] = 3
    example_mask[14:16, 0] = 3
    # LN4
    example_mask[1:8, 1:4] = 4
    # LN5
    example_mask[2:8, 11] = 5
    # LN6
    example_mask[1, 13:15] = 6
    example_mask[2:4, 14:16] = 6
    example_mask[4:6, 15:17] = 6
    example_mask[6, 16:18] = 6
    '''
    # print(example_mask)
    # Remember to skip idx 0, that is not a lead
    # for idx in range(1, 7):
        # Lwidth, N = calculate_lead_width(example_mask, idx)
    # for idx in lead_idx[1:]:
        # Lwidth, N = calculate_lead_width(masked_labeled_leads, idx)
        # lead_lenghts[Lwidth] = lead_lenghts.get(Lwidth, 0) + N
        # total_N += N
    # print(lead_lenghts)
    # print(total_N)
    # for width, count in lead_lenghts.items():
        # lead_lenghts[width] = (6.25 * count) / width
    # print(lead_lenghts)
    # mean_width = (6.25 * 6.25 * total_N) / sum(lead_lenghts.values())
    # print(mean_width)
    # print(sum(lead_lenghts.values()))
    '''
    map_proj = ccrs.NorthPolarStereo(central_longitude=-45)
    data_proj = ccrs.PlateCarree()
    binary_cmap = mcolors.ListedColormap(['black', 'white'])
    binary_cmap.set_bad('red')
    ice_colormap = cmocean.cm.ice.copy()
    ice_colormap.set_bad('red')
    fig, ax = plt.subplots(ncols = 2, nrows=3, subplot_kw= {'projection': map_proj}, figsize = (20, 30))
    ax[0,0].set_extent(extent, crs = data_proj)
    ax[0,1].set_extent(extent, crs = data_proj)
    ax[1,0].set_extent(extent, crs = data_proj)
    ax[1,1].set_extent(extent, crs = data_proj)
    ax[2,0].set_extent(extent, crs = data_proj)
    ax[2,1].set_extent([-180, 180, 70, 90], crs = data_proj)
    ax[0,0].pcolormesh(lon, lat, TIC_amsr, transform = data_proj, cmap = 'hot')
    ax[0,1].pcolormesh(lon, lat, np.where(masked_labeled_leads > 0, TIC_amsr, 0), transform = data_proj, cmap = 'hot')
    ax[1,0].pcolormesh(lon, lat, np.where(labeled_leads > 0, 1, 0), transform = data_proj, cmap = 'binary')
    ax[1,1].pcolormesh(lon, lat, np.where(masked_labeled_leads > 0, 1, 0), transform = data_proj, cmap = 'binary')
    ax[2,0].pcolormesh(lon, lat, amsr89v, transform = data_proj, cmap = 'cubehelix')
    ax[2,1].pcolormesh(lon, lat, amsrsic, transform = data_proj, cmap = ice_colormap)
    fig.savefig("test_LeadGeometry.png", bbox_inches = 'tight')
    '''



if __name__ == "__main__":
    main()