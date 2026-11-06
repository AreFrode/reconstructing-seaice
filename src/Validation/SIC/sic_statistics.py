import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path().resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import netCDF4
import pickle
import glob
import datetime
import cmocean
import numpy as np
import pandas as pd

from statsmodels.tsa.stattools import acf
from tqdm import tqdm
from collections import defaultdict
from matplotlib import path as mpath, dates as mdates, patches as mpatches

from config.paths import NOWWIND_INFERENCE, NSIDC_HR_DATA_ROOT, NOWWIND_NSIDC_RAW_DATA
from SIC_Retrievals.nasateam import nasateam_sic

def parse_date(p):
    date = pathlib.Path(p).stem.rsplit("_", 1)[1][:8]
    return int(date[:4]), int(date[4:6])

def densify_polygon(corners, n=200):
    pts = corners + [corners[0]]
    lon, lat = [], []
    for (lo0, la0), (lo1, la1) in zip(pts[:-1], pts[1:]):
        lon.append(np.linspace(lo0, lo1, n, endpoint=False))
        lat.append(np.linspace(la0, la1, n, endpoint=False))
    lon.append([pts[-1][0]]); lat.append([pts[-1][1]])
    return np.concatenate(lon), np.concatenate(lat)

def get_subregion_mask(lat, lon, corners, n=200):
    lon = (np.asarray(lon) + 180) % 360 - 180
    plon, plat = densify_polygon(corners, n)
    poly = mpath.Path(np.column_stack([plon, plat]))
    pts = np.column_stack([lon.ravel(), np.asarray(lat).ravel()])
    return poly.contains_points(pts).reshape(lon.shape)


def compute_amsr_sic_cover(sic_dict):

    with netCDF4.Dataset(f"{NSIDC_HR_DATA_ROOT}/NSIDC-0780_SeaIceRegions_PS-N12.5km_v1.0.nc", 'r') as nc_land:
        lsmask = np.where(nc_land.variables["sea_ice_region_surface_mask"][:] >= 30, 1, 0)

    with netCDF4.Dataset(sic_dict[2003][0], "r") as nc:
        lat = nc.variables['lat_lr'][:]
        lon = nc.variables['lon_lr'][:]

    subdomain_corners = [
        (-27.5, 69),  # SW
        (18, 72),     # SE
        (21, 82),     # NE
        (-27.5, 82)   # NW
    ]

    subregion_mask = get_subregion_mask(lat, lon, subdomain_corners)

    amsre_period = np.arange(2003, 2011)
    amsre_path = f"{NOWWIND_NSIDC_RAW_DATA}/amsr-aq"

    results = {}

    for period in tqdm(amsre_period):
        results[period] = {}

        for file in tqdm(sic_dict[period], leave = False):
            yyyymmdd = file[-13:-5]


            with netCDF4.Dataset(f"{amsre_path}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/AMSR_UE_L3_SeaIce12km_B04_{yyyymmdd}.nc", "r") as nc:
                amsr19v = nc.variables['tb19v'][0]
                amsr19h = nc.variables['tb19h'][0]
                amsr23v = nc.variables['tb23v'][0]
                amsr37v = nc.variables['tb37v'][0]
 
            amsr_sic = nasateam_sic(amsr19v, amsr19h, amsr23v, amsr37v, "AMSR")
            amsr_sic = np.where(lsmask == 1, -1, amsr_sic)
            subregion_sic = np.where(subregion_mask, amsr_sic, np.nan)

            valid_sic = np.where(subregion_sic >= 15, 1, 0)
            valid_pixels = np.where(subregion_sic >= 0, 1, 0)

            results[period][yyyymmdd] = valid_sic.sum() / valid_pixels.sum()


    amsr2_period = np.arange(2012, 2025)
    amsr2_path = f"{NOWWIND_NSIDC_RAW_DATA}/amsr2-gw1"

    for period in tqdm(amsr2_period):
        results[period] = {}

        for file in tqdm(sic_dict[period], leave = False):
            yyyymmdd = file[-13:-5]


            with netCDF4.Dataset(f"{amsr2_path}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/AMSR_U2_L3_SeaIce12km_B04_{yyyymmdd}.nc", "r") as nc:
                amsr19v = nc.variables['tb19v'][0]
                amsr19h = nc.variables['tb19h'][0]
                amsr23v = nc.variables['tb23v'][0]
                amsr37v = nc.variables['tb37v'][0]
 
            amsr_sic = nasateam_sic(amsr19v, amsr19h, amsr23v, amsr37v, "AMSR")
            amsr_sic = np.where(lsmask == 1, -1, amsr_sic)
            subregion_sic = np.where(subregion_mask, amsr_sic, np.nan)

            valid_sic = np.where(subregion_sic >= 15, 1, 0)
            valid_pixels = np.where(subregion_sic >= 0, 1, 0)

            results[period][yyyymmdd] = valid_sic.sum() / valid_pixels.sum()

    with open(f"{PROJECT_ROOT}/Validation/SIC/results/AMSR_2003-2024.p", "wb") as fp:
        pickle.dump(results, fp, protocol=pickle.HIGHEST_PROTOCOL)

    return results

def compute_ssmi_sic_cover(sic_dict):

    with netCDF4.Dataset(f"{NSIDC_HR_DATA_ROOT}/NSIDC-0780_SeaIceRegions_PS-N12.5km_v1.0.nc", 'r') as nc_land:
        lsmask = np.where(nc_land.variables["sea_ice_region_surface_mask"][:] >= 30, 1, 0)

    with netCDF4.Dataset(sic_dict[2003][0], "r") as nc:
        lat = nc.variables['lat_lr'][:]
        lon = nc.variables['lon_lr'][:]

    subdomain_corners = [
        (-27.5, 69),  # SW
        (18, 72),     # SE
        (21, 82),     # NE
        (-27.5, 82)   # NW
    ]

    subregion_mask = get_subregion_mask(lat, lon, subdomain_corners)

    f11_period = np.arange(1992, 1995)
    f11_path = f"{NOWWIND_NSIDC_RAW_DATA}/ssmi-f11"

    results = {}

    for period in tqdm(f11_period):
        results[period] = {}

        for file in tqdm(sic_dict[period], leave = False):
            yyyymmdd = file[-13:-5]


            with netCDF4.Dataset(f"{f11_path}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_F11_25km_{yyyymmdd}_v6.0.nc", "r") as nc:
                ssmi19v = nc.variables['tb19v'][0]
                ssmi19h = nc.variables['tb19h'][0]
                ssmi23v = nc.variables['tb22v'][0]
                ssmi37v = nc.variables['tb37v'][0]
 
            ssmi_sic = nasateam_sic(ssmi19v, ssmi19h, ssmi23v, ssmi37v, "F11")
            ssmi_sic = np.where(lsmask == 1, -1, ssmi_sic)
            subregion_sic = np.where(subregion_mask, ssmi_sic, np.nan)

            valid_sic = np.where(subregion_sic >= 15, 1, 0)
            valid_pixels = np.where(subregion_sic >= 0, 1, 0)

            results[period][yyyymmdd] = valid_sic.sum() / valid_pixels.sum()


    f13_period = np.arange(1995, 2007)
    f13_path = f"{NOWWIND_NSIDC_RAW_DATA}/ssmi-f13"

    for period in tqdm(f13_period):
        results[period] = {}

        for file in tqdm(sic_dict[period], leave = False):
            yyyymmdd = file[-13:-5]


            with netCDF4.Dataset(f"{f13_path}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_F13_25km_{yyyymmdd}_v6.0.nc", "r") as nc:
                ssmi19v = nc.variables['tb19v'][0]
                ssmi19h = nc.variables['tb19h'][0]
                ssmi23v = nc.variables['tb22v'][0]
                ssmi37v = nc.variables['tb37v'][0]
 
            ssmi_sic = nasateam_sic(ssmi19v, ssmi19h, ssmi23v, ssmi37v, "F13")
            ssmi_sic = np.where(lsmask == 1, -1, ssmi_sic)
            subregion_sic = np.where(subregion_mask, ssmi_sic, np.nan)

            valid_sic = np.where(subregion_sic >= 15, 1, 0)
            valid_pixels = np.where(subregion_sic >= 0, 1, 0)

            results[period][yyyymmdd] = valid_sic.sum() / valid_pixels.sum()

    f17_period = np.arange(2007, 2017)
    f17_path = f"{NOWWIND_NSIDC_RAW_DATA}/ssmis-f17"

    for period in tqdm(f17_period):
        results[period] = {}

        for file in tqdm(sic_dict[period], leave = False):
            yyyymmdd = file[-13:-5]


            with netCDF4.Dataset(f"{f17_path}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_F17_25km_{yyyymmdd}_v6.0.nc", "r") as nc:
                ssmi19v = nc.variables['tb19v'][0]
                ssmi19h = nc.variables['tb19h'][0]
                ssmi23v = nc.variables['tb22v'][0]
                ssmi37v = nc.variables['tb37v'][0]
 
            ssmi_sic = nasateam_sic(ssmi19v, ssmi19h, ssmi23v, ssmi37v, "F17")
            ssmi_sic = np.where(lsmask == 1, -1, ssmi_sic)
            subregion_sic = np.where(subregion_mask, ssmi_sic, np.nan)

            valid_sic = np.where(subregion_sic >= 15, 1, 0)
            valid_pixels = np.where(subregion_sic >= 0, 1, 0)

            results[period][yyyymmdd] = valid_sic.sum() / valid_pixels.sum()

    f18_period = np.arange(2017, 2025)
    f18_path = f"{NOWWIND_NSIDC_RAW_DATA}/ssmis-f18"

    for period in tqdm(f18_period):
        results[period] = {}

        for file in tqdm(sic_dict[period], leave = False):
            yyyymmdd = file[-13:-5]


            with netCDF4.Dataset(f"{f18_path}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_F18_25km_{yyyymmdd}_v6.0.nc", "r") as nc:
                ssmi19v = nc.variables['tb19v'][0]
                ssmi19h = nc.variables['tb19h'][0]
                ssmi23v = nc.variables['tb22v'][0]
                ssmi37v = nc.variables['tb37v'][0]
 
            ssmi_sic = nasateam_sic(ssmi19v, ssmi19h, ssmi23v, ssmi37v, "F18")
            ssmi_sic = np.where(lsmask == 1, -1, ssmi_sic)
            subregion_sic = np.where(subregion_mask, ssmi_sic, np.nan)

            valid_sic = np.where(subregion_sic >= 15, 1, 0)
            valid_pixels = np.where(subregion_sic >= 0, 1, 0)

            results[period][yyyymmdd] = valid_sic.sum() / valid_pixels.sum()


    with open(f"{PROJECT_ROOT}/Validation/SIC/results/SSMI_1992-2024.p", "wb") as fp:
        pickle.dump(results, fp, protocol=pickle.HIGHEST_PROTOCOL)

    return results

def compute_diffusion_sic_cover(sic_dict):

    with netCDF4.Dataset(f"{NSIDC_HR_DATA_ROOT}/NSIDC-0780_SeaIceRegions_PS-N12.5km_v1.0.nc", 'r') as nc_land:
        lsmask = np.where(nc_land.variables["sea_ice_region_surface_mask"][:] >= 30, 1, 0)

    with netCDF4.Dataset(sic_dict[2003][0], "r") as nc:
        lat = nc.variables['lat_lr'][:]
        lon = nc.variables['lon_lr'][:]

    subdomain_corners = [
        (-27.5, 69),  # SW
        (18, 72),     # SE
        (21, 82),     # NE
        (-27.5, 82)   # NW
    ]

    subregion_mask = get_subregion_mask(lat, lon, subdomain_corners)

    diff_period = np.append(np.arange(1992, 2003), 2011)

    results = {}

    for period in tqdm(diff_period):
        results[period] = {}

        for file in tqdm(sic_dict[period], leave = False):
            yyyymmdd = file[-13:-5]


            with netCDF4.Dataset(file, "r") as nc:
                diff19v = nc.variables['sr_tb19v'][0]
                diff19h = nc.variables['sr_tb19h'][0]
                diff23v = nc.variables['sr_tb23v'][0]
                diff37v = nc.variables['sr_tb37v'][0]
 
            diff_sic = nasateam_sic(diff19v, diff19h, diff23v, diff37v, "AMSR")
            diff_sic = np.where(lsmask == 1, -1, diff_sic)
            subregion_sic = np.where(subregion_mask, diff_sic, np.nan)

            valid_sic = np.where(subregion_sic >= 15, 1, 0)
            valid_pixels = np.where(subregion_sic >= 0, 1, 0)

            results[period][yyyymmdd] = valid_sic.sum() / valid_pixels.sum()


    with open(f"{PROJECT_ROOT}/Validation/SIC/results/DIFFUSION_1992-2002_2011.p", "wb") as fp:
        pickle.dump(results, fp, protocol=pickle.HIGHEST_PROTOCOL)

    return results

def sic_cover_greenland(fig, ax, base_font = 16):
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]
    PATH = f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}"

    files = sorted(glob.glob(f"{PATH}/*/*/*/*.nc"))

    keep_months = {11, 12, 1}

    groups = defaultdict(list)
    for path in files:
        year, month = parse_date(path)
        if month not in keep_months:
            continue

        # Group continuous months to same season
        season = year - 1 if month == 1 else year
        groups[season].append(path)


    groups = dict(sorted(groups.items()))

    # Start with processing AMSR files, 2003 - 2024
    try:
        with open(f"{PROJECT_ROOT}/Validation/SIC/results/AMSR_2003-2024.p", "rb") as fp:
            amsr_sic_cover_2003_2024 = pickle.load(fp)

    except FileNotFoundError:
        amsr_sic_cover_2003_2024 = compute_amsr_sic_cover(groups)

    try:
        with open(f"{PROJECT_ROOT}/Validation/SIC/results/SSMI_1992-2002.p", "rb") as fp:
            ssmi_sic_cover_1992_2002 = pickle.load(fp)

    except FileNotFoundError:
        ssmi_sic_cover_1992_2002 = compute_ssmi_sic_cover(groups)

    try:
        with open(f"{PROJECT_ROOT}/Validation/SIC/results/DIFFUSION_1992-2002.p", "rb") as fp:
            diffusion_sic_cover_1992_2002 = pickle.load(fp)

    except FileNotFoundError:
        diffusion_sic_cover_1992_2002 = compute_diffusion_sic_cover(groups)

    

    ssmi_years = []
    ssmi_mean_values = []
    ssmi_std_values = []

    amsr_years = []
    amsr_mean_values = []
    amsr_std_values = [] 

    diff_mean_values = []
    diff_std_values = []

    # SSMI
    for key, value in ssmi_sic_cover_1992_2002.items():
        ssmi_years.append(datetime.datetime.strptime(key.astype(str), "%Y"))

        curr_df = pd.DataFrame.from_dict(value, orient = "index", columns = ["ice coverage fraction"])
        curr_df.index = pd.to_datetime(curr_df.index.astype(str), format = "%Y%m%d")

        ssmi_mean_values.append(curr_df.mean())
        ssmi_std_values.append(curr_df.std())

    # Diffusion
    for key, value in diffusion_sic_cover_1992_2002.items():
        curr_df = pd.DataFrame.from_dict(value, orient = "index", columns = ["ice coverage fraction"])
        curr_df.index = pd.to_datetime(curr_df.index.astype(str), format = "%Y%m%d")

        diff_mean_values.append(curr_df.mean())
        diff_std_values.append(curr_df.std())

    # AMSR
    for key, value in amsr_sic_cover_2003_2024.items():
        amsr_years.append(datetime.datetime.strptime(key.astype(str), "%Y"))
        curr_df = pd.DataFrame.from_dict(value, orient = "index", columns = ["ice coverage fraction"])
        curr_df.index = pd.to_datetime(curr_df.index.astype(str), format = "%Y%m%d")

        amsr_mean_values.append(curr_df.mean())
        amsr_std_values.append(curr_df.std())

    ssmi_years = np.array(ssmi_years)
    amsr_years = np.array(amsr_years)

    ssmi_mean_values = np.array(ssmi_mean_values).flatten()
    ssmi_std_values = np.array(ssmi_std_values).flatten()
    amsr_mean_values = np.array(amsr_mean_values).flatten()
    amsr_std_values = np.array(amsr_std_values).flatten()
    diff_mean_values = np.array(diff_mean_values).flatten()
    diff_std_values = np.array(diff_std_values).flatten()

    print(ssmi_mean_values - diff_mean_values)
    print((ssmi_mean_values - diff_mean_values).mean())


    ax.plot(ssmi_years, ssmi_mean_values, 'o', color = "#56B4E9", mec = 'k', label = "SSM/IS")
    ax.fill_between(ssmi_years, ssmi_mean_values - ssmi_std_values, ssmi_mean_values + ssmi_std_values, alpha = 0.25, color = "C0")

    ax.plot(amsr_years, amsr_mean_values, 'o', color = "#E69F00", mec = 'k', label = "AMSR")
    ax.fill_between(amsr_years, amsr_mean_values - amsr_std_values, amsr_mean_values + amsr_std_values, alpha = 0.25, color = "C1")

    ax.plot(ssmi_years, diff_mean_values, 'o', color = "#009E73", mec = 'k', label = "Diffusion")
    ax.fill_between(ssmi_years, diff_mean_values - diff_std_values, diff_mean_values + diff_std_values, alpha = 0.25, color = "C2")

    ax.set_title("Greenland sea", fontsize = base_font, fontweight = "bold")
    ax.set_ylabel("Fractional sea-ice coverage", fontsize = base_font - 2)

    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.set_xlabel("Year", fontsize = base_font - 2)
    ax.xaxis.set_major_locator(mdates.YearLocator(8))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    ax.grid(True)

    handles, labels = ax.get_legend_handles_labels()
    handles.append(mpatches.Patch(facecolor = "gray", alpha = 0.25, label = r"$\pm\mathrm{std}$"))
    ax.legend(handles = handles, fontsize = base_font - 4, framealpha = 0.9)

    return fig, ax


def main():
    from matplotlib import pyplot as plt
    base_font = 16

    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]
    PATH = f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}"

    files = sorted(glob.glob(f"{PATH}/*/*/*/*.nc"))

    keep_months = {11, 12, 1}

    groups = defaultdict(list)
    for path in files:
        year, month = parse_date(path)
        if month not in keep_months:
            continue

        # Group continuous months to same season
        season = year - 1 if month == 1 else year
        groups[season].append(path)


    groups = dict(sorted(groups.items()))


    # Start with processing AMSR files, 2003 - 2024
    try:
        with open(f"{PROJECT_ROOT}/Validation/SIC/results/AMSR_2003-2024.p", "rb") as fp:
            amsr_sic_cover_2003_2024 = pickle.load(fp)

    except FileNotFoundError:
        amsr_sic_cover_2003_2024 = compute_amsr_sic_cover(groups)

    try:
        with open(f"{PROJECT_ROOT}/Validation/SIC/results/SSMI_1992-2024.p", "rb") as fp:
            ssmi_sic_cover_1992_2024 = pickle.load(fp)

    except FileNotFoundError:
        ssmi_sic_cover_1992_2024 = compute_ssmi_sic_cover(groups)

    try:
        with open(f"{PROJECT_ROOT}/Validation/SIC/results/DIFFUSION_1992-2002_2011.p", "rb") as fp:
            diffusion_sic_cover_1992_2002_2011 = pickle.load(fp)

    except FileNotFoundError:
        diffusion_sic_cover_1992_2002_2011 = compute_diffusion_sic_cover(groups)

    

    ssmi_years = []
    ssmi_mean_values = []
    ssmi_std_values = []

    amsr_years = []
    amsr_mean_values = []
    amsr_std_values = [] 

    diff_mean_values = []
    diff_std_values = []

    # SSMI
    for key, value in ssmi_sic_cover_1992_2024.items():
        ssmi_years.append(datetime.datetime.strptime(key.astype(str), "%Y"))

        curr_df = pd.DataFrame.from_dict(value, orient = "index", columns = ["ice coverage fraction"])
        curr_df.index = pd.to_datetime(curr_df.index.astype(str), format = "%Y%m%d")

        ssmi_mean_values.append(curr_df.mean())
        ssmi_std_values.append(curr_df.std())

    # Diffusion
    for key, value in diffusion_sic_cover_1992_2002_2011.items():
        curr_df = pd.DataFrame.from_dict(value, orient = "index", columns = ["ice coverage fraction"])
        curr_df.index = pd.to_datetime(curr_df.index.astype(str), format = "%Y%m%d")

        diff_mean_values.append(curr_df.mean())
        diff_std_values.append(curr_df.std())

    # AMSR
    for key, value in amsr_sic_cover_2003_2024.items():
        amsr_years.append(datetime.datetime.strptime(key.astype(str), "%Y"))
        curr_df = pd.DataFrame.from_dict(value, orient = "index", columns = ["ice coverage fraction"])
        curr_df.index = pd.to_datetime(curr_df.index.astype(str), format = "%Y%m%d")

        amsr_mean_values.append(curr_df.mean())
        amsr_std_values.append(curr_df.std())

    ssmi_years = np.array(ssmi_years)
    amsr_years = np.array(amsr_years)

    ssmi_mean_values = np.array(ssmi_mean_values).flatten()
    ssmi_std_values = np.array(ssmi_std_values).flatten()
    amsr_mean_values = np.array(amsr_mean_values).flatten()
    amsr_std_values = np.array(amsr_std_values).flatten()
    diff_mean_values = np.array(diff_mean_values).flatten()
    diff_std_values = np.array(diff_std_values).flatten()

    print(ssmi_mean_values[:12] - diff_mean_values[:12])
    print((ssmi_mean_values[:12] - diff_mean_values[:12]).mean())

    fig, ax = plt.subplots(figsize = (10, 8))

    ax.plot(ssmi_years, ssmi_mean_values, 'o', color = "#56B4E9", mec = 'k', label = "SSM/IS")
    ax.fill_between(ssmi_years, ssmi_mean_values - ssmi_std_values, ssmi_mean_values + ssmi_std_values, alpha = 0.25, color = "C0")

    ax.plot(amsr_years, amsr_mean_values, 'o', color = "#E69F00", mec = 'k', label = "AMSR")
    ax.fill_between(amsr_years, amsr_mean_values - amsr_std_values, amsr_mean_values + amsr_std_values, alpha = 0.25, color = "C1")

    ax.plot(ssmi_years[:11], diff_mean_values[:-1], 'o', color = "#009E73", mec = 'k', label = "Diffusion")
    ax.fill_between(ssmi_years[:11], diff_mean_values[:-1] - diff_std_values[:-1], diff_mean_values[:-1] + diff_std_values[:-1], alpha = 0.25, color = "C2")

    ax.plot(datetime.datetime.strptime(str(2011), "%Y"), diff_mean_values[-1], 'o', color = "#009E73", mec = 'k', label = "Diffusion")
    ax.errorbar(datetime.datetime.strptime(str(2011), "%Y"), diff_mean_values[-1], diff_std_values[-1], alpha = 0.25, color = "C2")

    ax.set_title("Greenland sea", fontsize = base_font, fontweight = "bold")
    ax.set_ylabel("Fractional sea-ice coverage", fontsize = base_font - 2)

    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.set_xlabel("Year", fontsize = base_font - 2)
    ax.xaxis.set_major_locator(mdates.YearLocator(8))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    ax.grid(True)

    handles, labels = ax.get_legend_handles_labels()
    handles.append(mpatches.Patch(facecolor = "gray", alpha = 0.25, label = r"$\pm\mathrm{std}$"))
    ax.legend(handles = handles, fontsize = base_font - 4, framealpha = 0.9)

    fig.savefig(f"{PROJECT_ROOT}/Validation/SIC/figures/greenland_ice_cover_full_ssmi.png", bbox_inches = 'tight', dpi = 300)

if __name__ == "__main__":
    main()