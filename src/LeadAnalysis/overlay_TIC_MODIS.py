import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import glob
import satpy
import skimage
import netCDF4
import cmocean
import scipy
import numpy as np

from matplotlib import pyplot as plt, patches as mpatches, ticker as mticker, colors as mcolors
from pyhdf.SD import SD, SDC
from cartopy import crs as ccrs
from cartopy.mpl.gridliner import LATITUDE_FORMATTER


from config.paths import NSIDC_HR_DATA_ROOT, NOWWIND_ROOT, NOWWIND_INFERENCE, PATH_LEADS

def hide_lat_label(x, pos, VAL = 76):
    if x == VAL:
        return ""
    return LATITUDE_FORMATTER(x, pos)

def derive_seam_mask(lon, threshold = 180):
    diff_axis1 = np.abs(np.diff(lon, axis=1)) > threshold
    diff_axis0 = np.abs(np.diff(lon, axis=0)) > threshold

    seam_mask = np.zeros(lon.shape, dtype = bool)

    seam_mask[:, :-1] |= diff_axis1
    seam_mask[:, 1:] |= diff_axis1

    seam_mask[:-1, :] |= diff_axis0
    seam_mask[1:, :] |= diff_axis0

    return seam_mask


def derive_modis_leads(modis_path):
    hdf = SD(modis_path, SDC.READ)

    try:
        lat = hdf.select('Latitude')[:]
        lon = hdf.select('Longitude')[:]
        IST = hdf.select('Ice_Surface_Temperature')

        ist = IST.scale_factor * (IST[:] - IST.add_offset)

    finally:
        hdf.end()

    # This is just to mask out lead-signals occurring close to land and clouds
    # I also want to remove isolated land/cloud signals,
    # Since they blow up with binary dilation over real leads
    lcmask = np.where(np.logical_or(ist == 25, ist == 50), 1, 0)
    labeled = skimage.measure.label(lcmask, connectivity = 2, background = 0)
    sizes = np.bincount(labeled.ravel())

    isolated_labels = np.where(sizes[1:] <= 500)[0] + 1
    lcmask[np.isin(labeled, isolated_labels)] = 0
    land_cloud_mask = scipy.ndimage.binary_dilation(lcmask, iterations = 12)

    n_5km, m_5km = lat.shape
    n_1km, m_1km = ist.shape
    r_5km = 2 + 5 * np.arange(n_5km)
    c_5km = 2 + 5 * np.arange(m_5km)

    interp_lat = scipy.interpolate.RegularGridInterpolator(
        (r_5km, c_5km), lat, method = 'linear', bounds_error = False, fill_value = None
    )

    interp_lon = scipy.interpolate.RegularGridInterpolator(
        (r_5km, c_5km), lon, method = 'linear', bounds_error = False, fill_value = None
    )

    grid_r, grid_c = np.meshgrid(np.arange(n_1km), np.arange(m_1km), indexing="ij")
    eval_points = np.stack((grid_r.ravel(), grid_c.ravel()), axis = -1)

    lat_1km = interp_lat(eval_points).reshape(n_1km, m_1km)
    lon_1km = interp_lon(eval_points).reshape(n_1km, m_1km)

    # Define potential leads as IST differences that are significantly warmer than local neighborhood
    # This is not aiming to be a correct implementation, only partially to resolve potential leads
    # Reiser et.al 2020
    valid = ist > 50
    ist_masked = np.where(valid, ist, 0)

    anomaly = ist_masked - scipy.ndimage.median_filter(ist_masked, size = 51)

    local_mean = scipy.ndimage.uniform_filter(ist_masked, size = 51)
    local_meansquared = scipy.ndimage.uniform_filter(ist_masked ** 2, size = 51)
    local_std = np.sqrt(local_meansquared - local_mean ** 2)

    potential_leads = (anomaly > (local_std))
    predicted_leads = np.where(land_cloud_mask == False, potential_leads, 0)

    # Remaining clouds detected as leads manually screened
    # This only occurs on the north-east side of greenland
    predicted_leads[:, :500] = 0

    return lat_1km, lon_1km, predicted_leads

def validate_against_modis(fig, ax1, ax2, ax3, base_font = 16):
    file_names = [
        f"{PATH_LEADS}/Data/MODIS/MYD02HKM.A2024088.0930.061.2024088191654.hdf",
        f"{PATH_LEADS}/Data/MODIS/MYD03.A2024088.0930.061.2024088165049.hdf",
    ]

    myd29_file = f"{PATH_LEADS}/Data/MODIS/MYD29.A2024088.0930.061.2024088192712.hdf"

    myd29_lat, myd29_lon, myd29_leads = derive_modis_leads(myd29_file)

    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]
    yyyymmdd = "20240328"

    scn = satpy.scene.Scene(filenames = file_names, reader = "modis_l1b")
    scn.load(["true_color"])
    local_scn = scn.resample(resampler="native")

    swath_def = local_scn["true_color"].attrs["area"]
    area_def = swath_def.compute_optimal_bb_area(
        proj_dict={"proj": "stere", "lat_0": 90, "lat_ts": 70, "lon_0": -45},
        resolution = 500,
        # resolution = 4000,
    )

    local_scn = local_scn.resample(area_def)
    lon, lat = local_scn["true_color"].attrs["area"].get_lonlats()

    image = np.clip(
        satpy.writers.get_enhanced_image(local_scn["true_color"]).data.values,
        0,
        1,
    )

    rgb = image.transpose(1, 2, 0)

    extent = [-5, 10, 78, 83]

    with netCDF4.Dataset(f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc") as nc:
        lat_hr = nc.variables['lat_hr'][:]
        lon_hr = nc.variables['lon_hr'][:]

    # Mask out seam at lon = 0
    # Otherwise, this causes pcolormesh to create a large artefact
    seam_mask_leads = derive_seam_mask(lon_hr)


    with netCDF4.Dataset(f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}/sr/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/tic_sic_{yyyymmdd}.nc", "r") as nc:
        sr_masked_labeled_leads = nc.variables['tic'][:]

    with netCDF4.Dataset(f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}/amsr/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/tic_sic_{yyyymmdd}.nc", "r") as nc:
        amsr_masked_labeled_leads = nc.variables['tic'][:]

    data_proj = ccrs.PlateCarree()

    lead_cmap = mcolors.ListedColormap("#F18C08")

    ax1.set_extent(extent, crs = data_proj)
    ax2.set_extent(extent, crs = data_proj)
    ax3.set_extent(extent, crs = data_proj)

    ax1.pcolormesh(lon, lat, rgb, transform = data_proj)
    ax1.pcolormesh(myd29_lon, myd29_lat, np.where(myd29_leads, 1, np.nan), transform = data_proj, cmap = lead_cmap, alpha = 0.3)
    gl1 = ax1.gridlines(color = "black",
                  alpha = 0.3,
                  linewidth = 0.5,
                  draw_labels = {"bottom": "x", "right": "y"},
                  y_inline = False,
                  yformatter = mticker.FuncFormatter(hide_lat_label),
                  xlabel_style = {"rotation": 0},
                  ylabel_style = {"rotation": 45},
                  )

    gl1.xpadding = 10


    ax2.pcolormesh(lon, lat, rgb, transform = data_proj)
    sr_lead_field = np.where(sr_masked_labeled_leads, 1, np.nan)
    sr_lead_field[seam_mask_leads] = np.nan
    ax2.pcolormesh(lon_hr, lat_hr, sr_lead_field, transform = data_proj, cmap = lead_cmap, alpha = 0.3)
    gl2 = ax2.gridlines(color = "black",
                  alpha = 0.3,
                  linewidth = 0.5,
                  draw_labels = {"bottom": "x", "right": "y"},
                  y_inline = False,
                  yformatter = mticker.FuncFormatter(hide_lat_label),
                  xlabel_style = {"rotation": 0},
                  ylabel_style = {"rotation": 45},
    )

    gl2.xpadding = 10


    ax3.pcolormesh(lon, lat, rgb, transform = data_proj)
    ax3.pcolormesh(lon_hr, lat_hr, np.where(amsr_masked_labeled_leads, 1, np.nan), transform = data_proj, cmap = lead_cmap, alpha = 0.3)
    gl3 = ax3.gridlines(color = "black",
                  alpha = 0.3,
                  linewidth = 0.5,
                  draw_labels = {"bottom": "x", "right": "y"},
                  y_inline = False,
                  yformatter = mticker.FuncFormatter(hide_lat_label),
                  xlabel_style = {"rotation": 0},
                  ylabel_style = {"rotation": 45},
    )

    gl3.xpadding = 10

    ax1.set_title("MODIS potential leads", fontsize = base_font, fontweight = "bold")
    ax2.set_title("Diffusion leads", fontsize = base_font, fontweight = "bold")
    ax3.set_title("AMSR leads", fontsize = base_font, fontweight = "bold")

    lead_patch = mpatches.Patch(facecolor = plt.get_cmap(lead_cmap)(1), alpha = 0.4, edgecolor = "none", label = "Detected leads")
    ax3.legend(handles = [lead_patch], loc = "lower left", fontsize = base_font - 4, framealpha = 0.8)

    return fig, ax1, ax2, ax3



def _load_sr(nc, lsmask, member = 0):
    tb89v = np.ma.masked_where(lsmask == 1, nc.variables['sr_tb89v'][member, :])

    return tb89v

def _load_amsr(nc, lsmask):
    tb89v = np.ma.masked_where(lsmask == 1, nc.variables['amsr_tb89v'][:])

    return tb89v

def main():
    file_name = glob.glob(
        f"{PATH_LEADS}/Data/MODIS/MYD02HKM.A2024088.0930.061.2024088191654.hdf"
    )
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]
    yyyymmdd = "20240328"

    # Download MODIS
    band = "true_color_uncorrected"

    scn = satpy.scene.Scene(filenames = file_name, reader = 'modis_l1b')
    scn.load([band])

    lon, lat = scn[band].attrs["area"].get_lonlats()

    extent = [
        -60,
        10,
        79,
        90
    ]


    image = scn[band].values

    # Download TIC

    with netCDF4.Dataset(f"{NSIDC_HR_DATA_ROOT}/NSIDC-0780_SeaIceRegions_PS-N6.25km_v1.0.nc", 'r') as nc_land:
        lsmask = np.where(nc_land.variables["sea_ice_region_surface_mask"][:] >= 30, 1, 0)

    
    with netCDF4.Dataset(f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc") as nc:
        tb89v = _load_sr(nc, lsmask)
        lat_hr = nc.variables['lat_hr'][:]
        lon_hr = nc.variables['lon_hr'][:]

    with netCDF4.Dataset(f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc") as nc:
        amsr89v = _load_amsr(nc, lsmask)


    with netCDF4.Dataset(f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}/sr/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/tic_sic_{yyyymmdd}.nc", "r") as nc:
        sr_sic = nc.variables['sic'][:]
        sr_masked_labeled_leads = nc.variables['tic'][:]

    with netCDF4.Dataset(f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}/amsr/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/tic_sic_{yyyymmdd}.nc", "r") as nc:
        amsr_sic = nc.variables['sic'][:]
        amsr_masked_labeled_leads = nc.variables['tic'][:]



    map_proj = ccrs.NorthPolarStereo(central_longitude=-45, true_scale_latitude=70)
    data_proj = ccrs.PlateCarree()

    fig, ax = plt.subplots(2, 3, figsize = (24, 20), subplot_kw = {"projection": map_proj}, constrained_layout = True)

    ax[0,1].set_title("AMSR2", fontsize = 24)
    ax[0,0].pcolormesh(lon_hr, lat_hr, amsr89v, transform = data_proj, cmap = cmocean.cm.thermal)
    ax[0,1].pcolormesh(lon_hr, lat_hr, amsr_sic, transform = data_proj, cmap = cmocean.cm.ice)
    ax[0,1].pcolormesh(lon_hr, lat_hr, np.where(amsr_masked_labeled_leads, 1, np.nan), transform = data_proj, cmap = "autumn")

    ax[0,2].pcolormesh(lon, lat, image[2], transform = data_proj, cmap = "Greys")
    ax[0,2].pcolormesh(lon_hr, lat_hr, np.where(amsr_masked_labeled_leads, 1, np.nan), transform = data_proj, cmap = "autumn", alpha = 0.4)

    ax[1,1].set_title("Diffusion", fontsize = 24)
    ax[1,0].pcolormesh(lon_hr, lat_hr, tb89v, transform = data_proj, cmap = cmocean.cm.thermal)
    ax[1,1].pcolormesh(lon_hr, lat_hr, sr_sic, transform = data_proj, cmap = cmocean.cm.ice)
    ax[1,1].pcolormesh(lon_hr, lat_hr, np.where(sr_masked_labeled_leads, 1, np.nan), transform = data_proj, cmap = "autumn")

    ax[1,2].pcolormesh(lon, lat, image[2], transform = data_proj, cmap = "Greys")
    ax[1,2].pcolormesh(lon_hr, lat_hr, np.where(sr_masked_labeled_leads, 1, np.nan), transform = data_proj, cmap = "autumn", alpha = 0.4)

    for i in range(2):
        for j in range(3):
            ax[i, j].set_extent(extent, crs = data_proj)

    fig.suptitle("Comparisson with MODIS band 3, 28 March 2024", fontsize = 32)

    fig.savefig(f"{PATH_LEADS}/figures/modis_tic_overlay.png", dpi = 300)


    


if __name__ == "__main__":
    main()