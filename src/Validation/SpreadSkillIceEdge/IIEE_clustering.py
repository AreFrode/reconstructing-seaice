import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path().resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import netCDF4
import pickle
import glob
import numpy as np
import pandas as pd

from tqdm import tqdm
from matplotlib import pyplot as plt, ticker as mticker

from config.paths import NOWWIND_INFERENCE, NSIDC_HR_DATA_ROOT, NOWWIND_NSIDC_RAW_DATA
from SIC_Retrievals.nasateam import nasateam_sic

def scale_factor_map(lat, dx = 12.5, phi0_deg = 70.):
    phi = np.deg2rad(lat)
    phi0 = np.deg2rad(phi0_deg)
    area_scale = ((1 + np.sin(phi)) / (1 + np.sin(phi0))) ** 2
    return (dx ** 2) * area_scale

def IIEE(sic_pred, sic_target, mask, scale_factor_area, threshold = 15):
    valid = (mask != 1)

    a_plus = np.logical_and(sic_pred >= threshold, sic_target < threshold) & valid
    a_minus = np.logical_and(sic_target >= threshold, sic_pred < threshold) & valid


    result = (a_plus * scale_factor_area).sum(axis = (-2, -1)) + (a_minus * scale_factor_area).sum(axis = (-2, -1))

    return result



def compute_spread_skill(files, amsr_path):
    results = {}

    with netCDF4.Dataset(f"{NSIDC_HR_DATA_ROOT}/NSIDC-0780_SeaIceRegions_PS-N12.5km_v1.0.nc", 'r') as nc_land:
        lsmask = np.where(nc_land.variables["sea_ice_region_surface_mask"][:] >= 30, 1, 0)
        seaiceregion = np.where((nc_land.variables['sea_ice_region'][:] >= 1) & (nc_land.variables['sea_ice_region'][:] <= 18), nc_land.variables['sea_ice_region'][:], 0)

    def sic_conditions(sic, criterion = 1):
        return (
            (seaiceregion == 0)
            | (lsmask == 1)
            | (sic < criterion)
        )

    prog_bar = tqdm(files)

    amsr_platform = amsr_path.split("/")[-1].split("-")[-1]
    if amsr_platform == "gw1":
        amsr_str = "2"
        out_str = "2024"

    else:
        amsr_str = "E"
        out_str = "2003"

    for f in prog_bar:
        yyyymmdd = f[-13:-5]
        prog_bar.set_description(yyyymmdd)
        results[yyyymmdd] = {}

        with netCDF4.Dataset(f, "r") as nc:
            sr19v = nc.variables['sr_tb19v'][:]
            sr19h = nc.variables['sr_tb19h'][:]
            sr23v = nc.variables['sr_tb23v'][:]
            sr37v = nc.variables['sr_tb37v'][:]

            scale_factor_area = scale_factor_map(nc.variables['lat_lr'][:])

        sr_sic = np.zeros_like(sr37v)
        spread = np.zeros(sr37v.shape[0])

        for i in range(sr37v.shape[0]):
            sr_sic[i] = nasateam_sic(sr19v[i], sr19h[i], sr23v[i], sr37v[i], "AMSR")
            sr_sic[i] = np.ma.masked_where(sic_conditions(sr_sic[i]), sr_sic[i])

        sr_sic_ens = np.nanmean(sr_sic, axis = 0)

        with netCDF4.Dataset(f"{amsr_path}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/AMSR_U{amsr_str}_L3_SeaIce12km_B04_{yyyymmdd}.nc", "r") as nc:
            amsr19v = nc.variables['tb19v'][0]
            amsr19h = nc.variables['tb19h'][0]
            amsr23v = nc.variables['tb23v'][0]
            amsr37v = nc.variables['tb37v'][0]

        amsr_mask = np.ma.getmask(amsr37v)

        amsr_sic = nasateam_sic(amsr19v, amsr19h, amsr23v, amsr37v, "AMSR")
        amsr_sic = np.ma.masked_where(sic_conditions(amsr_sic), amsr_sic)

        total_mask = np.clip(lsmask + amsr_mask, a_min = 0, a_max = 1)

        for i in range(sr37v.shape[0]):
            spread[i] = IIEE(sr_sic[i], sr_sic_ens, total_mask, scale_factor_area)


        skill = IIEE(sr_sic_ens, amsr_sic, total_mask, scale_factor_area)

        results[yyyymmdd]['spread'] = spread
        results[yyyymmdd]['skill'] = skill


        R = np.mean(spread) / skill

        results[yyyymmdd]['R'] = R

        prog_bar.set_postfix({"R": R})




    with open(f"{PROJECT_ROOT}/Validation/SpreadSkillIceEdge/results/{out_str}_results.p", "wb") as fp:
        pickle.dump(results, fp, protocol=pickle.HIGHEST_PROTOCOL)

    return results

def thousands(x, pos):
    return f"{x/1e3:.0f}k"

def IIEE_spread_skill(fig, ax, base_font = 16):
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]
    PATH_2024 = f"{NOWWIND_INFERENCE}/predictions/{mode}/arch_transformer_deep_HR_19-23-37-89_10082035/2024"
    PATH_2003 = f"{NOWWIND_INFERENCE}/predictions/{mode}/arch_transformer_deep_HR_19-23-37-89_10082035/2003"

    files_2024 = sorted(glob.glob(f"{PATH_2024}/*/*/*.nc"))
    files_2003 = sorted(glob.glob(f"{PATH_2003}/*/*/*.nc"))

    try:
        with open(f"{PROJECT_ROOT}/Validation/SpreadSkillIceEdge/results/2024_results.p", "rb") as fp:
            results_2024 = pickle.load(fp)

    except FileNotFoundError:
        results_2024 = compute_spread_skill(files_2024, f"{NOWWIND_NSIDC_RAW_DATA}/amsr2-gw1")

    try:
        with open(f"{PROJECT_ROOT}/Validation/SpreadSkillIceEdge/results/2003_results.p", "rb") as fp:
            results_2003 = pickle.load(fp)

    except FileNotFoundError:
        results_2003 = compute_spread_skill(files_2003, f"{NOWWIND_NSIDC_RAW_DATA}/amsr2-gw1")

    
    df2024 = pd.DataFrame.from_dict(results_2024, orient = "index")

    df2024["spread_mean"] = df2024["spread"].apply(np.mean)

    ax.scatter(df2024['spread_mean'], df2024['skill'], alpha = 0.7, label = "2024")

    df2003 = pd.DataFrame.from_dict(results_2003, orient = "index")

    df2003["spread_mean"] = df2003["spread"].apply(np.mean)

    ax.scatter(df2003['spread_mean'], df2003['skill'], alpha = 0.7, label = "2003")

    lims = [
        min(df2024["spread_mean"].min(), df2024["skill"].min(), df2003["spread_mean"].min(), df2003["skill"].min()),
        max(df2024["spread_mean"].max(), df2024["skill"].max(), df2003["spread_mean"].max(), df2003["skill"].max())
    ]
    ax.plot(lims, lims, "k--", lw=1.5, label="Perfect model")

    ax.set_title("Daily IIEE spread/skill", fontsize = base_font, fontweight = 'bold')
    ax.set_xlabel("Ensemble spread-IIEE", fontsize = base_font - 2)
    ax.set_ylabel("Ensemble skill-IIEE", fontsize = base_font - 2)

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(thousands))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(thousands))

    ax.grid(True)
    ax.set_box_aspect(1)
    ax.legend(fontsize = base_font - 4, framealpha = 0.9)

    return fig, ax


def main():
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]
    PATH_2024 = f"{NOWWIND_INFERENCE}/predictions/{mode}/arch_transformer_deep_HR_19-23-37-89_10082035/2024"
    PATH_2003 = f"{NOWWIND_INFERENCE}/predictions/{mode}/arch_transformer_deep_HR_19-23-37-89_10082035/2003"

    files_2024 = sorted(glob.glob(f"{PATH_2024}/*/*/*.nc"))
    files_2003 = sorted(glob.glob(f"{PATH_2003}/*/*/*.nc"))

    try:
        with open(f"{PROJECT_ROOT}/Validation/SpreadSkillIceEdge/results/2024_results.p", "rb") as fp:
            results_2024 = pickle.load(fp)

    except FileNotFoundError:
        results_2024 = compute_spread_skill(files_2024, f"{NOWWIND_NSIDC_RAW_DATA}/amsr2-gw1")


    try:
        with open(f"{PROJECT_ROOT}/Validation/SpreadSkillIceEdge/results/2003_results.p", "rb") as fp:
            results_2003 = pickle.load(fp)

    except FileNotFoundError:
        results_2003 = compute_spread_skill(files_2003, f"{NOWWIND_NSIDC_RAW_DATA}/amsr-aq")

    df2024 = pd.DataFrame.from_dict(results_2024, orient = "index")

    print(f"{df2024['R'].median()=}")
    print(f"{df2024['R'].quantile(q=0.05)=}")
    print(f"{df2024['R'].quantile(q=0.25)=}")
    print(f"{df2024['R'].quantile(q=0.75)=}")
    print(f"{df2024['R'].quantile(q=0.95)=}")

    df2003 = pd.DataFrame.from_dict(results_2003, orient = "index")

    print(f"{df2003['R'].median()=}")
    print(f"{df2003['R'].quantile(q=0.05)=}")
    print(f"{df2003['R'].quantile(q=0.25)=}")
    print(f"{df2003['R'].quantile(q=0.75)=}")
    print(f"{df2003['R'].quantile(q=0.95)=}")

if __name__ == "__main__":
    main()