import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import torch
import os
import pyproj
import netCDF4
import warnings
import json
import itertools

import numpy as np

from glob import glob
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from config.paths import NSIDC_HR_DATA_ROOT, NSIDC_RAW_DATA, OUTPUT_ROOT, PATH_INFERENCE, PATH_SIC_RETS, NSIDC_ROOT, NOWWIND_INFERENCE, NSIDC_HR_2009_ROOT, NSIDC_TRAIN_F13, NSIDC_TRAIN_F13F17, NSIDC_TRAIN_F17, NSIDC_TRAIN_F18

from CommonFunctions import read_config_from_csv
from Models.NSIDC_HR_diffusion_sde import LitDiffusionEDM
from Models.samplers import MultiResHeunStochasticSampler
from NSIDCSRHRZarrDataloader import make_dataloader, read_normalization_file
from SIC_Algorithms import KKA

from matplotlib import pyplot as plt

def write_full_output_nc(x19v, x19h, x23v, x37v, x89v, x_mask_1937, x_mask_89, y19v, y19h, y23v, y37v, y89v, y_mask_1937, y_mask_89, y_pred19v, y_pred19h, y_pred23v, y_pred37v, y_pred89v, sample_date, config, x_grid_lr, y_grid_lr, x_grid_hr, y_grid_hr, lat_lr, lon_lr, lat_hr, lon_hr):
    year = sample_date[:4]
    month = sample_date[4:6]
    day = sample_date[6:8]

    netcdf_path = f"{config['path_output']}/predictions/{config['mode']}/{config['model_name']}/{year}/{month}/{day}/"

    # Load lsmask
    with netCDF4.Dataset(f"{NSIDC_HR_DATA_ROOT}/NSIDC-0780_SeaIceRegions_PS-N12.5km_v1.0.nc", "r") as nc_lsmask:
        lsmask_lr = nc_lsmask['sea_ice_region_surface_mask'][:]

    # Specify that we only keep computed sea ice in an NSIDC sea ice sector
    ocean_no_region_specified_mask = np.where(lsmask_lr == 0, 0, 1)

    # Derive lsmask from NSIDC sectors
    lsmask_lr = np.where(lsmask_lr > 29, 1, 0)

    if not os.path.exists(netcdf_path):
        os.makedirs(netcdf_path)

    with netCDF4.Dataset(f"{netcdf_path}SR-AMSRSSMI_nh-PS-125_{year}{month}{day}12.nc", "w") as ncfile:
        # Create dimensions
        ncfile.createDimension('bs', y_pred19v.shape[0])
        ncfile.createDimension('y_lr', x19v.shape[1])          # 928 y-coordinates
        ncfile.createDimension('x_lr', x19v.shape[2])          # 736 x-coordinates
        ncfile.createDimension('y_hr', x89v.shape[1])
        ncfile.createDimension('x_hr', x89v.shape[2])

        # Create variables
        ncfile.createVariable('x_lr', 'f4', ('x_lr'))
        ncfile['x_lr'][:] = x_grid_lr
        ncfile['x_lr'].standard_name = '12.5km_projection_x_coordinate'
        ncfile['x_lr'].units = "m"

        ncfile.createVariable('y_lr', 'f4', ('y_lr'))
        ncfile['y_lr'][:] = y_grid_lr
        ncfile['y_lr'].standard_name = '12.5km_projection_y_coordinate'
        ncfile['y_lr'].units = "m"

        ncfile.createVariable('x_hr', 'f4', ('x_hr'))
        ncfile['x_hr'][:] = x_grid_hr
        ncfile['x_hr'].standard_name = '6.25m_projection_x_coordinate'
        ncfile['x_hr'].units = "m"

        ncfile.createVariable('y_hr', 'f4', ('y_hr'))
        ncfile['y_hr'][:] = y_grid_hr
        ncfile['y_hr'].standard_name = '6.25km_projection_y_coordinate'
        ncfile['y_hr'].units = "m"

        ncfile.createVariable('lat_lr', 'f4', ('y_lr', 'x_lr'))
        ncfile['lat_lr'][:] = lat_lr
        ncfile['lat_lr'].standard_name = 'latitude'
        ncfile['lat_lr'].units = "degrees"

        ncfile.createVariable('lon_lr', 'f4', ('y_lr', 'x_lr'))
        ncfile['lon_lr'][:] = lon_lr
        ncfile['lon_lr'].standard_name = 'longitude'
        ncfile['lon_lr'].units = "degrees"

        ncfile.createVariable('lat_hr', 'f4', ('y_hr', 'x_hr'))
        ncfile['lat_hr'][:] = lat_hr
        ncfile['lat_hr'].standard_name = 'latitude'
        ncfile['lat_hr'].units = "degrees"

        ncfile.createVariable('lon_hr', 'f4', ('y_hr', 'x_hr'))
        ncfile['lon_hr'][:] = lon_hr
        ncfile['lon_hr'].standard_name = 'longitude'
        ncfile['lon_hr'].units = "degrees"

        ncfile.createVariable('lsmask_lr', 'f4', ('y_lr', 'x_lr'))
        ncfile['lsmask_lr'][:] = lsmask_lr
        ncfile['lsmask_lr'].standard_name = 'Land sea mask'
        ncfile['lsmask_lr'].units = "Binary [0/1]"

        ncfile.createVariable(config['fields_12.5km'][0], 'f4', ('y_lr', 'x_lr'))
        ncfile[config['fields_12.5km'][0]][:] = x19v[0]
        ncfile[config['fields_12.5km'][0]].standard_name = "SSMI 19v input"
        ncfile[config['fields_12.5km'][0]].units = 'Tb'

        ncfile.createVariable(config['fields_12.5km'][1], 'f4', ('y_lr', 'x_lr'))
        ncfile[config['fields_12.5km'][1]][:] = x19h[0]
        ncfile[config['fields_12.5km'][1]].standard_name = "SSMI 19h input"
        ncfile[config['fields_12.5km'][1]].units = 'Tb'

        ncfile.createVariable(config['fields_12.5km'][2], 'f4', ('y_lr', 'x_lr'))
        ncfile[config['fields_12.5km'][2]][:] = x23v[0]
        ncfile[config['fields_12.5km'][2]].standard_name = "SSMI 23v input"
        ncfile[config['fields_12.5km'][2]].units = 'Tb'

        ncfile.createVariable(config['fields_12.5km'][3], 'f4', ('y_lr', 'x_lr'))
        ncfile[config['fields_12.5km'][3]][:] = x37v[0]
        ncfile[config['fields_12.5km'][3]].standard_name = "SSMI 37h input"
        ncfile[config['fields_12.5km'][3]].units = 'Tb'

        ncfile.createVariable(config['fields_6.25km'][0], 'f4', ('y_hr', 'x_hr'))
        ncfile[config['fields_6.25km'][0]][:] = x89v[0]
        ncfile[config['fields_6.25km'][0]].standard_name = "SSMI 89v input"
        ncfile[config['fields_6.25km'][0]].units = 'Tb'

        ncfile.createVariable(config['fields_12.5km'][4], 'f4', ('y_lr', 'x_lr'))
        ncfile[config['fields_12.5km'][4]][:] = x_mask_1937[0]
        ncfile[config['fields_12.5km'][4]].standard_name = "SSMI mask"
        ncfile[config['fields_12.5km'][4]].units = 'Binary'

        ncfile.createVariable(config['fields_6.25km'][1], 'f4', ('y_hr', 'x_hr'))
        ncfile[config['fields_6.25km'][1]][:] = x_mask_89[0]
        ncfile[config['fields_6.25km'][1]].standard_name = "SSMI mask"
        ncfile[config['fields_6.25km'][1]].units = 'Binary'

        ncfile.createVariable(config['target_12.5km'][0], 'f4', ('y_lr', 'x_lr'))
        ncfile[config['target_12.5km'][0]][:] = y19v
        ncfile[config['target_12.5km'][0]].standard_name = "target AMSR2 19v"
        ncfile[config['target_12.5km'][0]].units = "Tb"

        ncfile.createVariable(config['target_12.5km'][1], 'f4', ('y_lr', 'x_lr'))
        ncfile[config['target_12.5km'][1]][:] = y19h
        ncfile[config['target_12.5km'][1]].standard_name = "target AMSR2 19h"
        ncfile[config['target_12.5km'][1]].units = "Tb"

        ncfile.createVariable(config['target_12.5km'][2], 'f4', ('y_lr', 'x_lr'))
        ncfile[config['target_12.5km'][2]][:] = y23v
        ncfile[config['target_12.5km'][2]].standard_name = "target AMSR2 23v"
        ncfile[config['target_12.5km'][2]].units = "Tb"

        ncfile.createVariable(config['target_12.5km'][3], 'f4', ('y_lr', 'x_lr'))
        ncfile[config['target_12.5km'][3]][:] = y37v
        ncfile[config['target_12.5km'][3]].standard_name = "target AMSR2 37v"
        ncfile[config['target_12.5km'][3]].units = "Tb"

        ncfile.createVariable(config['target_6.25km'][0], 'f4', ('y_hr', 'x_hr'))
        ncfile[config['target_6.25km'][0]][:] = y89v
        ncfile[config['target_6.25km'][0]].standard_name = "target AMSR2 89v"
        ncfile[config['target_6.25km'][0]].units = "Tb"

        ncfile.createVariable(config['target_12.5km'][4], 'f4', ('y_lr', 'x_lr'))
        ncfile[config['target_12.5km'][4]][:] = y_mask_1937
        ncfile[config['target_12.5km'][4]].standard_name = "AMSR mask"
        ncfile[config['target_12.5km'][4]].units = "Binary"

        ncfile.createVariable(config['target_6.25km'][1], 'f4', ('y_hr', 'x_hr'))
        ncfile[config['target_6.25km'][1]][:] = y_mask_89
        ncfile[config['target_6.25km'][1]].standard_name = "AMSR mask"
        ncfile[config['target_6.25km'][1]].units = "Binary"

        ncfile.createVariable('sr_tb19v', 'f4', ('bs', 'y_lr', 'x_lr'))
        ncfile['sr_tb19v'][:] = y_pred19v
        ncfile['sr_tb19v'].standard_name = "Predicted AMSR2 19v"
        ncfile['sr_tb19v'].units = "Tb"

        ncfile.createVariable('sr_tb19h', 'f4', ('bs', 'y_lr', 'x_lr'))
        ncfile['sr_tb19h'][:] = y_pred19h
        ncfile['sr_tb19h'].standard_name = "Predicted AMSR2 19h"
        ncfile['sr_tb19h'].units = "Tb"

        ncfile.createVariable('sr_tb23v', 'f4', ('bs', 'y_lr', 'x_lr'))
        ncfile['sr_tb23v'][:] = y_pred23v
        ncfile['sr_tb23v'].standard_name = "Predicted AMSR2 23v"
        ncfile['sr_tb23v'].units = "Tb"

        ncfile.createVariable('sr_tb37v', 'f4', ('bs', 'y_lr', 'x_lr'))
        ncfile['sr_tb37v'][:] = y_pred37v
        ncfile['sr_tb37v'].standard_name = "Predicted AMSR2 37v"
        ncfile['sr_tb37v'].units = "Tb"

        ncfile.createVariable('sr_tb89v', 'f4', ('bs', 'y_hr', 'x_hr'))
        ncfile['sr_tb89v'][:] = y_pred89v
        ncfile['sr_tb89v'].standard_name = "Predicted AMSR2 89v"
        ncfile['sr_tb89v'].units = "Tb"

        ncfile.createVariable('ensemble_mean_tb19v', 'f4', ('y_lr', 'x_lr'))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category = RuntimeWarning)
            ncfile['ensemble_mean_tb19v'][:] = np.nanmean(y_pred19v, axis = 0)
        ncfile['ensemble_mean_tb19v'].standard_name = "Ensemble mean AMSR2 19v"
        ncfile['ensemble_mean_tb19v'].units = "Tb"

        ncfile.createVariable('ensemble_mean_tb19h', 'f4', ('y_lr', 'x_lr'))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category = RuntimeWarning)
            ncfile['ensemble_mean_tb19h'][:] = np.nanmean(y_pred19h, axis = 0)
        ncfile['ensemble_mean_tb19h'].standard_name = "Ensemble mean AMSR2 19h"
        ncfile['ensemble_mean_tb19h'].units = "Tb"

        ncfile.createVariable('ensemble_mean_tb23v', 'f4', ('y_lr', 'x_lr'))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category = RuntimeWarning)
            ncfile['ensemble_mean_tb23v'][:] = np.nanmean(y_pred23v, axis = 0)
        ncfile['ensemble_mean_tb23v'].standard_name = "Ensemble mean AMSR2 23v"
        ncfile['ensemble_mean_tb23v'].units = "Tb"

        ncfile.createVariable('ensemble_mean_tb37v', 'f4', ('y_lr', 'x_lr'))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category = RuntimeWarning)
            ncfile['ensemble_mean_tb37v'][:] = np.nanmean(y_pred37v, axis = 0)
        ncfile['ensemble_mean_tb37v'].standard_name = "Ensemble mean AMSR2 37v"
        ncfile['ensemble_mean_tb37v'].units = "Tb"

        ncfile.createVariable('ensemble_mean_tb89v', 'f4', ('y_hr', 'x_hr'))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category = RuntimeWarning)
            ncfile['ensemble_mean_tb89v'][:] = np.nanmean(y_pred89v, axis = 0)
        ncfile['ensemble_mean_tb89v'].standard_name = "Ensemble mean AMSR2 89v"
        ncfile['ensemble_mean_tb89v'].units = "Tb"


def sort_by_epoch(file_path):
    filename = file_path.name
    epoch_path = filename.split('epoch=')[1]
    epoch_value = int(epoch_path.split('-')[0])
    return epoch_value


def main():
    warnings.filterwarnings('always', category = RuntimeWarning)

    device = torch.device('cuda') if torch.cuda.is_available() else 'cpu'
    torch.set_float32_matmul_precision('medium')


    weights = sys.argv[1]
    config = read_config_from_csv(f"{OUTPUT_ROOT}/configs/{weights}.csv")

    OUTPATH_DICT = {
        "digitalseaice": PATH_INFERENCE,
        "nowwind": NOWWIND_INFERENCE,
    }

    FOLDS_DICT = {
        "all": NSIDC_HR_DATA_ROOT,
        "f13": NSIDC_TRAIN_F13,
        "f13f17": NSIDC_TRAIN_F13F17,
        "f17": NSIDC_TRAIN_F17,
        "f18": NSIDC_TRAIN_F18,
    }


    config['path_output'] = OUTPATH_DICT.get(sys.argv[2], "digitalseaice")

    fold = sys.argv[3]
    FOLD_DIRECTORY = FOLDS_DICT[fold]

    testloader = make_dataloader(FOLD_DIRECTORY, split = 'test', mode = config['mode'])

    # Fallabck to manually point to file
    norm_constants = read_normalization_file(f"{FOLD_DIRECTORY}/normalization_constants_train.csv")
    num_ensemble_members = 12

    model_path = sorted(list(pathlib.Path(f"{OUTPUT_ROOT}/models/{config['model_name']}/").glob('*last.ckpt')), key = sort_by_epoch)[-1]

    print(f"Loaded model {model_path}")
    model = LitDiffusionEDM.load_from_checkpoint( model_path,
        config = config
    ).eval().to(device)

    
    with open(f"{FOLD_DIRECTORY}/zarr-test/SRSample_{config['mode']}.zarr/labels/zarr.json") as fp:
        prog_bar = tqdm(testloader, total = json.load(fp)["shape"][0])

    # Reduced prog bar, for memory monitoring
    # prog_bar = tqdm(testloader, total = 10)

    with netCDF4.Dataset(f"{NSIDC_RAW_DATA}/tmp/NSIDC0001_TB_PS_N12.5km_20210606_v6.0", 'r') as nc:
        x_lr_data = nc.variables['x'][:]
        y_lr_data = nc.variables['y'][:]

    # with netCDF4.Dataset(f"{NSIDC_RAW_DATA}/tmp_nsidc0001_6km/NSIDC0001_TB_PS_N12.5km_20210606_v6.0", 'r') as nc:
        # x_hr_data = nc.variables['x'][:]
        # y_hr_data = nc.variables['y'][:]

    with netCDF4.Dataset(f"{NSIDC_RAW_DATA}/amsr2-gw1/2020/01/AMSR_U2_L3_SeaIce12km_B04_20200101.nc", 'r') as nc:
        lat_lr = nc.variables['lat'][0]
        lon_lr = nc.variables['lon'][0]

    with netCDF4.Dataset(f"{NSIDC_RAW_DATA}/amsr2-gw1/2020/01/AMSR_U2_L3_SeaIce6km_B04_20200101.nc", 'r') as nc:
        lat_hr = nc.variables['lat'][0]
        lon_hr = nc.variables['lon'][0]

    # Derive 6.25km x,y from lat/lon in NSIDC PS projection
    transformer = pyproj.Transformer.from_crs(
        "EPSG:4326",
        "+proj=stere +lat_0=90 +lat_ts=70 +lon_0=-45 +k=1 +x_0=0 +y_0=0 +a=6378273 +b=6356889.449 +units=m +no_defs ",
        always_xy=True
    )
    x_hr_2d, y_hr_2d = transformer.transform(lon_hr, lat_hr)

    # Extract 1D coordinate vectors (valid for a regular grid)
    x_hr_data = x_hr_2d[0, :]   # first row → x varies along columns
    y_hr_data = y_hr_2d[:, 0]   # first column → y varies along rows


    executor = ThreadPoolExecutor(max_workers = 4)
    pending = []

    # Skip validating 2003 and 2012,
    # Start directly at 2024
    # This is a VERY quick and dirty solution, FIX
    # yyyy_str = '20240319'
    # yyyy_str = '20030313'


    # Modify Sampler-parameter
    # S_noise = 1.013

    with torch.no_grad():
        # counter = 0
        for metadata, sample_12, sample_6, target_12, target_6 in prog_bar:
            prog_bar.set_description(f"Predicting {metadata[0]}")
            metadata = str(metadata[0].item())

            # if yyyy_str not in metadata:
                # continue

            # Skip existing preds
            if os.path.isfile(f"{config['path_output']}/predictions/{config['mode']}/{config['model_name']}/{metadata[:4]}/{metadata[4:6]}/{metadata[6:8]}/SR-AMSRSSMI_nh-PS-125_{metadata[:4]}{metadata[4:6]}{metadata[6:8]}12.nc"):
                continue

            sample_12 = sample_12.float().to(device)
            sample_6 = sample_6.float().to(device)

            x_12 = sample_12.repeat(num_ensemble_members, 1, 1, 1)
            x_6 = sample_6.repeat(num_ensemble_members, 1, 1, 1)

            amsr_mask_1937 = target_12[:, -1:]
            amsr_mask_89 = target_6[:, -1:]

            pred_lr, pred_hr = model.predict_single_timestep(x_12,
                                                 x_6,
                                                 num_ensemble_members,
                                                 sampler = MultiResHeunStochasticSampler(),
                                                 n_inference_steps = 80
                                                )

            threshold = 1e-5
            input_ssmi19v = x_12[:, 0] * norm_constants.loc[f"ssmi_tb19v", 'std_values'] + norm_constants.loc[f"ssmi_tb19v", 'mean_values']
            input_ssmi19h = x_12[:, 1] * norm_constants.loc[f"ssmi_tb19h", 'std_values'] + norm_constants.loc[f"ssmi_tb19h", 'mean_values']
            input_ssmi23v = x_12[:, 2] * norm_constants.loc[f"ssmi_tb23v", 'std_values'] + norm_constants.loc[f"ssmi_tb23v", 'mean_values']
            input_ssmi37v = x_12[:, 3] * norm_constants.loc[f"ssmi_tb37v", 'std_values'] + norm_constants.loc[f"ssmi_tb37v", 'mean_values']
            input_ssmi89v = x_6[:, 0] * norm_constants.loc[f"ssmi_tb89v", 'std_values'] + norm_constants.loc[f"ssmi_tb89v", 'mean_values']
            input_ssmi_mask_1937 = x_12[:, 4]
            input_ssmi_mask_89 = x_6[:, 1]

            target_amsr19v = target_12[0, 0] * norm_constants.loc[f"amsr_tb19v", 'std_values'] + norm_constants.loc[f"amsr_tb19v", 'mean_values']
            target_amsr19h = target_12[0, 1] * norm_constants.loc[f"amsr_tb19h", 'std_values'] + norm_constants.loc[f"amsr_tb19h", 'mean_values']
            target_amsr23v = target_12[0, 2] * norm_constants.loc[f"amsr_tb23v", 'std_values'] + norm_constants.loc[f"amsr_tb23v", 'mean_values']
            target_amsr37v = target_12[0, 3] * norm_constants.loc[f"amsr_tb37v", 'std_values'] + norm_constants.loc[f"amsr_tb37v", 'mean_values']
            target_amsr89v = target_6[0, 0] * norm_constants.loc[f"amsr_tb89v", 'std_values'] + norm_constants.loc[f"amsr_tb89v", 'mean_values']

            predicted_amsr19v = pred_lr[:, 0] * norm_constants.loc[f"amsr_tb19v", 'std_values'] + norm_constants.loc[f"amsr_tb19v", 'mean_values']
            predicted_amsr19h = pred_lr[:, 1] * norm_constants.loc[f"amsr_tb19h", 'std_values'] + norm_constants.loc[f"amsr_tb19h", 'mean_values']
            predicted_amsr23v = pred_lr[:, 2] * norm_constants.loc[f"amsr_tb23v", 'std_values'] + norm_constants.loc[f"amsr_tb23v", 'mean_values']
            predicted_amsr37v = pred_lr[:, 3] * norm_constants.loc[f"amsr_tb37v", 'std_values'] + norm_constants.loc[f"amsr_tb37v", 'mean_values']
            predicted_amsr89v = pred_hr[:, 0] * norm_constants.loc[f"amsr_tb89v", 'std_values'] + norm_constants.loc[f"amsr_tb89v", 'mean_values']

            # This should not be necesarry for NSIDC data
            # input_ssmiv = torch.where(input_ssmiv == 0, float('nan'), input_ssmiv)
            # input_ssmih = torch.where(input_ssmih == 0, float('nan'), input_ssmih)

            # target_amsrv = torch.where(torch.abs(target_amsrv) < threshold, 0.0, target_amsrv)
            # target_amsrv = torch.where(target_amsrv == 0, float('nan'), target_amsrv)

            # target_amsrh = torch.where(torch.abs(target_amsrh) < threshold, 0.0, target_amsrh)
            # target_amsrh = torch.where(target_amsrh == 0, float('nan'), target_amsrh)

            # predicted_amsrv[predicted_amsrv < 5] = 0 # Remove noise close to 0
            # predicted_amsrv = torch.where(predicted_amsrv == 0, float('nan'), predicted_amsrv)

            # predicted_amsrh[predicted_amsrh < 5] = 0 # Remove noise close to 0
            # predicted_amsrh = torch.where(predicted_amsrh == 0, float('nan'), predicted_amsrh)

            future = executor.submit(
                write_full_output_nc,
                input_ssmi19v.cpu().detach().numpy(),
                input_ssmi19h.cpu().detach().numpy(),
                input_ssmi23v.cpu().detach().numpy(),
                input_ssmi37v.cpu().detach().numpy(),
                input_ssmi89v.cpu().detach().numpy(),
                input_ssmi_mask_1937.cpu().detach().numpy(),
                input_ssmi_mask_89.cpu().detach().numpy(),
                target_amsr19v.numpy(),
                target_amsr19h.numpy(),
                target_amsr23v.numpy(),
                target_amsr37v.numpy(),
                target_amsr89v.numpy(),
                amsr_mask_1937.numpy(),
                amsr_mask_89.numpy(),
                predicted_amsr19v.cpu().detach().numpy(),
                predicted_amsr19h.cpu().detach().numpy(),
                predicted_amsr23v.cpu().detach().numpy(),
                predicted_amsr37v.cpu().detach().numpy(),
                predicted_amsr89v.cpu().detach().numpy(),
                metadata,
                config,
                x_lr_data,
                y_lr_data,
                x_hr_data,
                y_hr_data,
                lat_lr,
                lon_lr,
                lat_hr,
                lon_hr
            )
            pending.append(future)

            break



    for f in pending:
        f.result()

    executor.shutdown()

            # if counter == 10:
                # break

            # counter += 1

    # torch.cuda.memory._dump_snapshot(f"{PATH_INFERENCE}/logs/memory/cuda_memory.pickle")
    # torch.cuda.memory._record_memory_history(enabled = None)

if __name__ == "__main__":
    main()
