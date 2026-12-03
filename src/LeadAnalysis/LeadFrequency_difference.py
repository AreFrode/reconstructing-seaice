import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import os
import glob
import netCDF4
import numpy as np

from pyproj import CRS, Transformer
from matplotlib import pyplot as plt, colors as mcolors
from cartopy import crs as ccrs, feature as cfeature

from config.paths import NOWWIND_ROOT, NOWWIND_INFERENCE, PATH_LEADS
from LeadAnalysis.LeadFrequency import get_data, compute_lfq

def get_subregion_mask(lat, lon, lat_min, lat_max, lon_min, lon_max):
    crs_geo = CRS.from_epsg(4326)
    crs_proj = CRS.from_epsg(3411)

    transformer = Transformer.from_crs(
        crs_geo,
        crs_proj,
        always_xy=True
    )

    x, y = transformer.transform(lon, lat)
    X, Y = transformer.transform(
        [lon_min, lon_max],
        [lat_min, lat_max]
    )

    x0, x1 = sorted(X)
    y0, y1 = sorted(Y)

    mask =  (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    return mask

def plot_subdomain_borders(ax, lat_min, lat_max, lon_min, lon_max):
    lon0, lon1, lat0, lat1 = lon_min, lon_max, lat_min, lat_max

    n = 200
    top = np.column_stack([np.linspace(lon0, lon1, n), np.full(n, lat1)])
    right = np.column_stack([np.full(n, lon1), np.linspace(lat1, lat0, n)])
    bottom = np.column_stack([np.linspace(lon1, lon0, n), np.full(n, lat0)])
    left = np.column_stack([np.full(n, lon0), np.linspace(lat1, lat0, n)])
    boundary = np.concatenate([top, right, bottom, left])

    map_proj = ccrs.NorthPolarStereo(-45, 70)
    xy = map_proj.transform_points(ccrs.PlateCarree(), boundary[:, 0], boundary[:, 1])
    x, y = xy[:, 0], xy[:, 1]

    x0, x1 = x.min(), x.max()
    y0, y1 = y.min(), y.max()

    xy_top = np.column_stack([np.linspace(x0, x1, n), np.full(n, y1)])
    xy_right = np.column_stack([np.full(n, x1), np.linspace(y1, y0, n)])
    xy_bottom = np.column_stack([np.linspace(x1, x0, n), np.full(n, y0)])
    xy_left = np.column_stack([np.full(n, x0), np.linspace(y0, y1, n)])
    xy_boundary = np.concatenate([xy_top, xy_right, xy_bottom, xy_left])

    ax.plot(xy_boundary[:, 0], xy_boundary[:, 1], transform = map_proj, color = 'red', lw = 1.5, zorder = 10)
    return ax, (x0, x1, y0, y1)

def lead_frequency_difference(fig, ax1, base_font = 16):
    data_proj = ccrs.PlateCarree()
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]

    PATH_DATA = f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}"

    with netCDF4.Dataset(sorted(glob.glob(f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}/2003/*/*/*.nc"))[0], "r") as nc:
        lat = nc["lat_hr"][:]
        lon = nc["lon_hr"][:]

    # with netCDF4.Dataset(f"{NOWWIND_ROOT}/NSIDC/Data/amsr2-gw1/2024/01/AMSR_U2_L3_SeaIce6km_B04_20240101.nc", "r") as nc:
        # proj4_str = getattr(nc["crs"], "proj4_string")

    # proj4_str = proj4_str.replace("hughes", "stere")
    # print(proj4_str)
    # exit()

    files_sr_cdr = get_data(PATH_DATA, "sr", exclude_years=set(map(str, range(2002, 2025))))

    cdr_lfq = compute_lfq(files_sr_cdr, f"{PATH_DATA}/arrays/1992-2001_lfq.npy")

    exclude_files_amsr2 = list(range(2002, 2015))
    exclude_files_amsr2.append(2025)

    files_amsr2 = get_data(PATH_DATA, "amsr", exclude_years=set(map(str, exclude_files_amsr2)))
    amsr2_lfq = compute_lfq(files_amsr2, f"{PATH_DATA}/arrays/2015-2024_lfq.npy")

    ax1.set_extent([-180, 180, 65, 90], crs = data_proj)


    bar1 = ax1.pcolormesh(lon, lat, amsr2_lfq - cdr_lfq, transform = data_proj, cmap = 'coolwarm', vmin = -0.2, vmax = 0.2)
    ax1.add_feature(cfeature.LAND, facecolor = "#3a3a3a", zorder = 2)
    ax1.coastlines(linewidth = 0.6, color = "white", zorder = 4)
    ax1.gridlines(color = "white", alpha = 0.3, linewidth = 0.5)

    cbar = fig.colorbar(bar1, ax = ax1, location = "bottom", fraction = 0.05, pad = 0.01, shrink = 0.9)
    cbar.set_label("Lead Frequency Difference [-]", fontsize = base_font - 2)
    cbar.ax.tick_params(labelsize = base_font - 4)

    ax1.set_title("Lead frequency change\n(2015 - 2024) minus (1992 - 2001)", fontsize = base_font, fontweight = "bold")

    elat0, elat1, elon0, elon1 = 79, 83, -160, -140
    ax1, edomaincoords = plot_subdomain_borders(ax1, elat0, elat1, elon0, elon1)

    plat0, plat1, plon0, plon1 = 71, 75, -164, -152
    ax1, pdomaincoords = plot_subdomain_borders(ax1, plat0, plat1, plon0, plon1)

    # rows, cols = np.where(mask)



    return fig, ax1, edomaincoords, pdomaincoords

def main():
    weights = sys.argv[1]
    PATH_DATA = f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}"

    with netCDF4.Dataset(sorted(glob.glob(f"{NOWWIND_INFERENCE}/predictions/{weights[-20:-9]}/{weights}/2003/**/**/*.nc"))[0], "r") as nc:
        lat = nc['lat_hr'][:]
        lon = nc['lon_hr'][:]

    files_sr_train = get_data(PATH_DATA, "sr", exclude_years=set(map(str,range(1992, 2004))))
    train_record_lfq_sr = compute_lfq(files_sr_train, f"{PATH_DATA}/arrays/train_record_lfq_sr.npy")

    files_sr_extended = get_data(PATH_DATA, "sr", exclude_years = set(map(str, range(2004, 2025))))
    extended_record_lfq_sr = compute_lfq(files_sr_extended, f"{PATH_DATA}/arrays/extended_record_lfq_sr.npy")

    # Compute seasonal lfq train
    train_seasonal_lfq_sr = np.empty((2, 3, *lat.shape))
    files_sr_train_nov = get_data(PATH_DATA, "sr", exclude_years=set(map(str,range(1992,2004))), exclude_months={"01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "12"})
    train_seasonal_lfq_sr[0,0] = compute_lfq(files_sr_train_nov, f"{PATH_DATA}/arrays/train_nov_record_lfq_sr.npy")

    files_sr_train_dec = get_data(PATH_DATA, "sr", exclude_years=set(map(str,range(1992,2004))), exclude_months={"01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11"})
    train_seasonal_lfq_sr[0,1] = compute_lfq(files_sr_train_dec, f"{PATH_DATA}/arrays/train_dec_record_lfq_sr.npy")

    files_sr_train_jan = get_data(PATH_DATA, "sr", exclude_years=set(map(str,range(1992,2004))), exclude_months={"02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"})
    train_seasonal_lfq_sr[0,2] = compute_lfq(files_sr_train_jan, f"{PATH_DATA}/arrays/train_jan_record_lfq_sr.npy")

    files_sr_train_feb = get_data(PATH_DATA, "sr", exclude_years=set(map(str,range(1992,2004))), exclude_months={"01", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"})
    train_seasonal_lfq_sr[1,0] = compute_lfq(files_sr_train_feb, f"{PATH_DATA}/arrays/train_feb_record_lfq_sr.npy")

    files_sr_train_mar = get_data(PATH_DATA, "sr", exclude_years=set(map(str,range(1992,2004))), exclude_months={"01", "02", "04", "05", "06", "07", "08", "09", "10", "11", "12"})
    train_seasonal_lfq_sr[1,1] = compute_lfq(files_sr_train_mar, f"{PATH_DATA}/arrays/train_mar_record_lfq_sr.npy")

    files_sr_train_apr = get_data(PATH_DATA, "sr", exclude_years=set(map(str,range(1992,2004))), exclude_months={"01", "02", "03", "05", "06", "07", "08", "09", "10", "11", "12"})
    train_seasonal_lfq_sr[1,2] = compute_lfq(files_sr_train_apr, f"{PATH_DATA}/arrays/train_apr_record_lfq_sr.npy")


    # Compute seasonal lfq extended
    extended_seasonal_lfq_sr = np.empty_like(train_seasonal_lfq_sr)
    files_sr_extended_nov = get_data(PATH_DATA, "sr", exclude_years=set(map(str,range(2004,2025))), exclude_months={"01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "12"})
    extended_seasonal_lfq_sr[0,0] = compute_lfq(files_sr_extended_nov, f"{PATH_DATA}/arrays/extended_nov_record_lfq_sr.npy")

    files_sr_extended_dec = get_data(PATH_DATA, "sr", exclude_years=set(map(str,range(2004,2025))), exclude_months={"01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11"})
    extended_seasonal_lfq_sr[0,1] = compute_lfq(files_sr_extended_dec, f"{PATH_DATA}/arrays/extended_dec_record_lfq_sr.npy")

    files_sr_extended_jan = get_data(PATH_DATA, "sr", exclude_years=set(map(str,range(2004,2025))), exclude_months={"02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"})
    extended_seasonal_lfq_sr[0,2] = compute_lfq(files_sr_extended_jan, f"{PATH_DATA}/arrays/extended_jan_record_lfq_sr.npy")

    files_sr_extended_feb = get_data(PATH_DATA, "sr", exclude_years=set(map(str,range(2004,2025))), exclude_months={"01", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"})
    extended_seasonal_lfq_sr[1,0] = compute_lfq(files_sr_extended_feb, f"{PATH_DATA}/arrays/extended_feb_record_lfq_sr.npy")

    files_sr_extended_mar = get_data(PATH_DATA, "sr", exclude_years=set(map(str,range(2004,2025))), exclude_months={"01", "02", "04", "05", "06", "07", "08", "09", "10", "11", "12"})
    extended_seasonal_lfq_sr[1,1] = compute_lfq(files_sr_extended_mar, f"{PATH_DATA}/arrays/extended_mar_record_lfq_sr.npy")

    files_sr_extended_apr = get_data(PATH_DATA, "sr", exclude_years=set(map(str,range(2004,2025))), exclude_months={"01", "02", "03", "05", "06", "07", "08", "09", "10", "11", "12"})
    extended_seasonal_lfq_sr[1,2] = compute_lfq(files_sr_extended_apr, f"{PATH_DATA}/arrays/extended_apr_record_lfq_sr.npy")

    # Plot figures
    FIG_PATHS = f"{PATH_LEADS}/figures"
    map_proj = ccrs.NorthPolarStereo(central_longitude = -45)
    data_proj = ccrs.PlateCarree()

    # Train - extended
    fig, ax = plt.subplots(ncols = 1, subplot_kw = {"projection": map_proj}, figsize = (15, 15))

    ax.set_extent([-180, 180, 65, 90], crs = data_proj)

    bar = ax.pcolormesh(lon, lat, train_record_lfq_sr - extended_record_lfq_sr, transform = data_proj, cmap = 'RdBu', norm = mcolors.CenteredNorm())
    fig.colorbar(bar)
    ax.set_title("Diffusion")

    fig.savefig(f"{FIG_PATHS}/LFQ_diffusion_train-extended_record.png", bbox_inches = 'tight')

    # Train - extended (seasonal agg)
    fig, ax = plt.subplots(nrows = 2, ncols = 3, subplot_kw = {"projection": map_proj}, figsize = (15, 12))

    half_range = np.max(np.abs(train_seasonal_lfq_sr - extended_seasonal_lfq_sr))
    norm = mcolors.CenteredNorm(halfrange = half_range)

    titles = [['Nov', 'Dec', 'Jan'], ['Feb', 'Mar', 'Apr']]

    for i in range(2):
        for j in range(3):
            ax[i, j].set_extent([-180, 180, 65, 90], crs = data_proj)
            bar = ax[i, j].pcolormesh(lon,
                                lat,
                                train_seasonal_lfq_sr[i, j] - extended_seasonal_lfq_sr[i, j], transform = data_proj,
                                cmap = "RdBu",
                                norm = norm)
            ax[i, j].set_title(titles[i][j])

    fig.subplots_adjust(right = .9)
    cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])

    fig.colorbar(bar, cax = cax)

    fig.savefig(f"{FIG_PATHS}/LFQ_diffusion_train-extended_seasonal.png", bbox_inches = 'tight')

if __name__ == "__main__":
    main()