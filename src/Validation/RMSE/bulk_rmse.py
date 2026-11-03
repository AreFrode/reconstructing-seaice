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
from matplotlib import pyplot as plt

from config.paths import NOWWIND_INFERENCE, NSIDC_HR_DATA_ROOT, NOWWIND_NSIDC_RAW_DATA
from SIC_Retrievals.nasateam import nasateam_sic


def scale_factor_map(lat, dx = 12.5, phi0_deg = 70.):
    phi = np.deg2rad(lat)
    phi0 = np.deg2rad(phi0_deg)
    area_scale = ((1 + np.sin(phi)) / (1 + np.sin(phi0))) ** 2
    return (dx ** 2) * area_scale


def rmse(pred, obs, mask, scale_area):
        err = scale_area * (pred - obs) ** 2
        return np.sqrt(
            np.sum(np.where(mask, 0, err), axis = (1, 2)) / 
            np.sum(np.where(mask, 0, scale_area)))


def compute_bulk_rmse(files, det_path, amsr_path, ssmi_path):
    results_diffusion = {}
    results_diffusion_ensmean = {}
    results_deterministic = {}
    results_ssmi = {}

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
        ssmi_str = "F18"
        out_str = "2024"

    else:
        amsr_str = "E"
        ssmi_str = "F13"
        out_str = "2003"

    for f in prog_bar:
        yyyymmdd = f[-13:-5]
        prog_bar.set_description(yyyymmdd)
        results_diffusion[yyyymmdd] = {}
        results_diffusion_ensmean[yyyymmdd] = {}
        results_deterministic[yyyymmdd] = {}
        results_ssmi[yyyymmdd] = {}

        with netCDF4.Dataset(f"{ssmi_path}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_{ssmi_str}_25km_{yyyymmdd}_v6.0.nc", "r") as nc:
            ssmi19v = nc.variables['tb19v'][:]
            ssmi19h = nc.variables['tb19h'][:]
            ssmi23v = nc.variables['tb22v'][:]
            ssmi37v = nc.variables['tb37v'][:]

        with netCDF4.Dataset(f"{ssmi_path}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_{ssmi_str}_12.5km_{yyyymmdd}_v6.0.nc", "r") as nc:
            ssmi89v = nc.variables['tb89v'][:]

        ssmi_mask_lr = np.ma.getmask(ssmi37v)
        ssmi_mask_hr = np.ma.getmask(ssmi89v)

        ssmi_sic = nasateam_sic(ssmi19v, ssmi19h, ssmi23v, ssmi37v, ssmi_str)
        ssmi_sic = np.ma.masked_where(sic_conditions(ssmi_sic), ssmi_sic)

        with netCDF4.Dataset(f, "r") as nc:
            sr19v = nc.variables['sr_tb19v'][:]
            sr19h = nc.variables['sr_tb19h'][:]
            sr23v = nc.variables['sr_tb23v'][:]
            sr37v = nc.variables['sr_tb37v'][:]
            sr89v = nc.variables['sr_tb89v'][:]

            scale_factor_area_125 = scale_factor_map(nc.variables['lat_lr'][:])
            scale_factor_area_625 = scale_factor_map(nc.variables['lat_hr'][:], dx = 6.25)

        ens_mean_sr19v = np.mean(sr19v, axis = (0))
        ens_mean_sr19h = np.mean(sr19h, axis = (0))
        ens_mean_sr23v = np.mean(sr23v, axis = (0))
        ens_mean_sr37v = np.mean(sr37v, axis = (0))
        ens_mean_sr89v = np.mean(sr89v, axis = (0))

        sr_sic = np.zeros_like(sr37v)
        for i in range(sr37v.shape[0]):
            sr_sic[i] = nasateam_sic(sr19v[i], sr19h[i], sr23v[i], sr37v[i], "AMSR")
            sr_sic[i] = np.ma.masked_where(sic_conditions(sr_sic[i]), sr_sic[i])

        ens_mean_sic = np.nanmean(sr_sic, axis = 0)

        with netCDF4.Dataset(f"{det_path}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc", "r") as nc:
            det19v = nc.variables['sr_tb19v'][:]
            det19h = nc.variables['sr_tb19h'][:]
            det23v = nc.variables['sr_tb23v'][:]
            det37v = nc.variables['sr_tb37v'][:]
            det89v = nc.variables['sr_tb89v'][:]

        det_sic = nasateam_sic(det19v, det19h, det23v, det37v, "AMSR")
        det_sic = np.ma.masked_where(sic_conditions(det_sic), det_sic)

        with netCDF4.Dataset(f"{amsr_path}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/AMSR_U{amsr_str}_L3_SeaIce12km_B04_{yyyymmdd}.nc", "r") as nc:
            amsr19v = nc.variables['tb19v'][:]
            amsr19h = nc.variables['tb19h'][:]
            amsr23v = nc.variables['tb23v'][:]
            amsr37v = nc.variables['tb37v'][:]

        with netCDF4.Dataset(f"{amsr_path}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/AMSR_U{amsr_str}_L3_SeaIce6km_B04_{yyyymmdd}.nc", "r") as nc:
            amsr89v = nc.variables['tb89v'][:]

        amsr_mask_lr = np.ma.getmask(amsr37v)
        amsr_mask_hr = np.ma.getmask(amsr89v)

        amsr_sic = nasateam_sic(amsr19v, amsr19h, amsr23v, amsr37v, "AMSR")
        amsr_sic = np.ma.masked_where(sic_conditions(amsr_sic), amsr_sic)

        total_mask_lr = np.clip(ssmi_mask_lr + amsr_mask_lr, a_min = 0, a_max = 1)
        total_mask_hr = np.clip(ssmi_mask_hr + amsr_mask_hr, a_min = 0, a_max = 1)

        results_diffusion[yyyymmdd]["rmse_19v"] = rmse(sr19v, amsr19v, total_mask_lr, scale_factor_area_125)
        results_diffusion[yyyymmdd]["rmse_19h"] = rmse(sr19h, amsr19h, total_mask_lr, scale_factor_area_125)
        results_diffusion[yyyymmdd]["rmse_23v"] = rmse(sr23v, amsr23v, total_mask_lr, scale_factor_area_125)
        results_diffusion[yyyymmdd]["rmse_37v"] = rmse(sr37v, amsr37v, total_mask_lr, scale_factor_area_125)
        results_diffusion[yyyymmdd]["rmse_sic"] = rmse(sr_sic, amsr_sic, total_mask_lr, scale_factor_area_125) 

        results_diffusion[yyyymmdd]["rmse_89v"] = rmse(sr89v, amsr89v, total_mask_hr, scale_factor_area_625)


        results_diffusion_ensmean[yyyymmdd]["rmse_19v"] = rmse(ens_mean_sr19v, amsr19v, total_mask_lr, scale_factor_area_125)
        results_diffusion_ensmean[yyyymmdd]["rmse_19h"] = rmse(ens_mean_sr19h, amsr19h, total_mask_lr, scale_factor_area_125)
        results_diffusion_ensmean[yyyymmdd]["rmse_23v"] = rmse(ens_mean_sr23v, amsr23v, total_mask_lr, scale_factor_area_125)
        results_diffusion_ensmean[yyyymmdd]["rmse_37v"] = rmse(ens_mean_sr37v, amsr37v, total_mask_lr, scale_factor_area_125)
        results_diffusion_ensmean[yyyymmdd]["rmse_sic"] = rmse(ens_mean_sic, amsr_sic, total_mask_lr, scale_factor_area_125)

        results_diffusion_ensmean[yyyymmdd]["rmse_89v"] = rmse(ens_mean_sr89v, amsr89v, total_mask_hr, scale_factor_area_625)
        
        results_deterministic[yyyymmdd]["rmse_19v"] = rmse(det19v, amsr19v, total_mask_lr, scale_factor_area_125)
        results_deterministic[yyyymmdd]["rmse_19h"] = rmse(det19h, amsr19h, total_mask_lr, scale_factor_area_125)
        results_deterministic[yyyymmdd]["rmse_23v"] = rmse(det23v, amsr23v, total_mask_lr, scale_factor_area_125)
        results_deterministic[yyyymmdd]["rmse_37v"] = rmse(det37v, amsr37v, total_mask_lr, scale_factor_area_125)
        results_deterministic[yyyymmdd]["rmse_sic"] = rmse(det_sic, amsr_sic, total_mask_lr, scale_factor_area_125)

        results_deterministic[yyyymmdd]["rmse_89v"] = rmse(det89v, amsr89v, total_mask_hr, scale_factor_area_625)
 
        results_ssmi[yyyymmdd]["rmse_19v"] = rmse(ssmi19v, amsr19v, total_mask_lr, scale_factor_area_125)
        results_ssmi[yyyymmdd]["rmse_19h"] = rmse(ssmi19h, amsr19h, total_mask_lr, scale_factor_area_125)
        results_ssmi[yyyymmdd]["rmse_23v"] = rmse(ssmi23v, amsr23v, total_mask_lr, scale_factor_area_125)
        results_ssmi[yyyymmdd]["rmse_37v"] = rmse(ssmi37v, amsr37v, total_mask_lr, scale_factor_area_125)
        results_ssmi[yyyymmdd]["rmse_sic"] = rmse(ssmi_sic, amsr_sic, total_mask_lr, scale_factor_area_125)

        results_ssmi[yyyymmdd]["rmse_89v"] = rmse(ssmi89v, amsr89v, total_mask_hr, scale_factor_area_625)

    with open(f"{PROJECT_ROOT}/Validation/RMSE/results/{out_str}_diffusion_bulk_rmse.p", "wb") as fp:
        pickle.dump(results_diffusion, fp, protocol=pickle.HIGHEST_PROTOCOL)

    with open(f"{PROJECT_ROOT}/Validation/RMSE/results/{out_str}_diffusion_ensmean_bulk_rmse.p", "wb") as fp:
        pickle.dump(results_diffusion_ensmean, fp, protocol=pickle.HIGHEST_PROTOCOL)

    with open(f"{PROJECT_ROOT}/Validation/RMSE/results/{out_str}_deterministic_bulk_rmse.p", "wb") as fp:
        pickle.dump(results_deterministic, fp, protocol=pickle.HIGHEST_PROTOCOL)

    with open(f"{PROJECT_ROOT}/Validation/RMSE/results/{out_str}_ssmi_bulk_rmse.p", "wb") as fp:
        pickle.dump(results_ssmi, fp, protocol=pickle.HIGHEST_PROTOCOL)
        
    return results_diffusion, results_diffusion_ensmean, results_deterministic, results_ssmi



def main():
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]
    PATH_2024 = f"{NOWWIND_INFERENCE}/predictions/{mode}/arch_transformer_deep_HR_19-23-37-89_10082035/2024"
    PATH_2003 = f"{NOWWIND_INFERENCE}/predictions/{mode}/arch_transformer_deep_HR_19-23-37-89_10082035/2003"

    PATH_DET = f"{NOWWIND_INFERENCE}/predictions/19-23-37-89/arch_transformer_deep_HR_Deterministic_19-23-37-89_10091557"

    files_2024 = sorted(glob.glob(f"{PATH_2024}/*/*/*.nc"))
    files_2003 = sorted(glob.glob(f"{PATH_2003}/*/*/*.nc"))

    try:
        with open(f"{PROJECT_ROOT}/Validation/RMSE/results/2003_diffusion_bulk_rmse.p", "rb") as fp:
            results_2003_diffusion = pickle.load(fp)

        with open(f"{PROJECT_ROOT}/Validation/RMSE/results/2003_diffusion_ensmean_bulk_rmse.p", "rb") as fp:
            results_2003_diffusion_ensmean = pickle.load(fp)

        with open(f"{PROJECT_ROOT}/Validation/RMSE/results/2003_deterministic_bulk_rmse.p", "rb") as fp:
            results_2003_deterministic = pickle.load(fp)

        with open(f"{PROJECT_ROOT}/Validation/RMSE/results/2003_ssmi_bulk_rmse.p", "rb") as fp:
            results_2003_ssmi = pickle.load(fp)

    except FileNotFoundError:
        results_2003_diffusion, results_2003_diffusion_ensmean, results_2003_deterministic, results_2003_ssmi = compute_bulk_rmse(files_2003, PATH_DET, f"{NOWWIND_NSIDC_RAW_DATA}/amsr-aq", f"{NOWWIND_NSIDC_RAW_DATA}/ssmi-f13")

    try:
        with open(f"{PROJECT_ROOT}/Validation/RMSE/results/2024_diffusion_bulk_rmse.p", "rb") as fp:
            results_2024_diffusion = pickle.load(fp)

        with open(f"{PROJECT_ROOT}/Validation/RMSE/results/2024_diffusion_ensmean_bulk_rmse.p", "rb") as fp:
            results_2024_diffusion_ensmean = pickle.load(fp)

        with open(f"{PROJECT_ROOT}/Validation/RMSE/results/2024_deterministic_bulk_rmse.p", "rb") as fp:
            results_2024_deterministic = pickle.load(fp)

        with open(f"{PROJECT_ROOT}/Validation/RMSE/results/2024_ssmi_bulk_rmse.p", "rb") as fp:
            results_2024_ssmi = pickle.load(fp)

    except FileNotFoundError:
        results_2024_diffusion, results_2024_diffusion_ensmean, results_2024_deterministic, results_2024_ssmi = compute_bulk_rmse(files_2024, PATH_DET, f"{NOWWIND_NSIDC_RAW_DATA}/amsr2-gw1", f"{NOWWIND_NSIDC_RAW_DATA}/ssmis-f18")


    diffusion_df_2003 = pd.DataFrame.from_dict(results_2003_diffusion, orient = "index").map(lambda x: np.mean(x))
    diffusion_df_2003.index = pd.to_datetime(diffusion_df_2003.index.astype(str), format = "%Y%m%d")

    ensmean_df_2003 = pd.DataFrame.from_dict(results_2003_diffusion_ensmean, orient = "index").map(lambda x: x[0])
    ensmean_df_2003.index = pd.to_datetime(ensmean_df_2003.index.astype(str), format = "%Y%m%d")

    deterministic_df_2003 = pd.DataFrame.from_dict(results_2003_deterministic, orient = "index").map(lambda x: x[0])
    deterministic_df_2003.index = pd.to_datetime(deterministic_df_2003.index.astype(str), format = "%Y%m%d")

    ssmi_df_2003 = pd.DataFrame.from_dict(results_2003_ssmi, orient = "index").map(lambda x: x[0])
    ssmi_df_2003.index = pd.to_datetime(ssmi_df_2003.index.astype(str), format = "%Y%m%d")

    print(f"{diffusion_df_2003.mean()=}")
    print(f"{ensmean_df_2003.mean()=}")
    print(f"{deterministic_df_2003.mean()}")
    print(f"{ssmi_df_2003.mean()=}")

    diffusion_df_2024 = pd.DataFrame.from_dict(results_2024_diffusion, orient = "index").map(lambda x: np.mean(x))
    diffusion_df_2024.index = pd.to_datetime(diffusion_df_2024.index.astype(str), format = "%Y%m%d")

    ensmean_df_2024 = pd.DataFrame.from_dict(results_2024_diffusion_ensmean, orient = "index").map(lambda x: x[0])
    ensmean_df_2024.index = pd.to_datetime(ensmean_df_2024.index.astype(str), format = "%Y%m%d")

    deterministic_df_2024 = pd.DataFrame.from_dict(results_2024_deterministic, orient = "index").map(lambda x: x[0])
    deterministic_df_2024.index = pd.to_datetime(deterministic_df_2024.index.astype(str), format = "%Y%m%d")

    ssmi_df_2024 = pd.DataFrame.from_dict(results_2024_ssmi, orient = "index").map(lambda x: x[0])
    ssmi_df_2024.index = pd.to_datetime(ssmi_df_2024.index.astype(str), format = "%Y%m%d")

    print(f"{diffusion_df_2024.mean()=}")
    print(f"{ensmean_df_2024.mean()=}")
    print(f"{deterministic_df_2024.mean()}")
    print(f"{ssmi_df_2024.mean()=}")

if __name__ == "__main__":
    main()