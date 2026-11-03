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
import h5py
import itertools

import numpy as np

from glob import glob
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from config.paths import NSIDC_HR_DATA_ROOT, NSIDC_RAW_DATA, OUTPUT_ROOT, PATH_INFERENCE, PATH_SIC_RETS, NSIDC_ROOT, NOWWIND_INFERENCE, NSIDC_REDUCED_TRAINING

from CommonFunctions import read_config_from_csv
from Models.NSIDC_HR_diffusion_sde import LitDiffusionEDM
from Models.samplers import MultiResHeunStochasticSampler
from NSIDCSRHRZarrDataloader import make_dataloader, read_normalization_file
from SIC_Algorithms import KKA

from matplotlib import pyplot as plt

def write_full_output_nc(y_pred19v, y_pred19h, y_pred23v, y_pred37v, y_pred89v, sample_date, config, x_grid_lr, y_grid_lr, x_grid_hr, y_grid_hr, lat_lr, lon_lr, lat_hr, lon_hr):
    h5py._errors.silence_errors()
    year = sample_date[:4]
    month = sample_date[4:6]
    day = sample_date[6:8]

    netcdf_path = f"{config['path_output']}/predictions/{config['mode']}/{config['model_name']}/{year}/{month}/{day}/"


    if not os.path.exists(netcdf_path):
        os.makedirs(netcdf_path)

    with netCDF4.Dataset(f"{netcdf_path}SR-AMSRSSMI_nh-PS-125_{year}{month}{day}12.nc", "w") as ncfile:
        # Create dimensions
        ncfile.createDimension('bs', y_pred19v.shape[0])
        ncfile.createDimension('y_lr', y_pred19v.shape[1])          # 928 y-coordinates
        ncfile.createDimension('x_lr', y_pred19v.shape[2])          # 736 x-coordinates
        ncfile.createDimension('y_hr', y_pred89v.shape[1])
        ncfile.createDimension('x_hr', y_pred89v.shape[2])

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

    config['path_output'] = OUTPATH_DICT.get(sys.argv[2], "digitalseaice")

    # norm_constants = read_normalization_file(f"{pathlib.Path(*pathlib.Path(PATH_DATA).parts[:-1])}/normalization_constants_train.csv")

    # Use this when Train script has been adapted
    # norm_constants = read_normalization_file(config['train_normalization'])

    # Fallabck to manually point to file
    norm_constants = read_normalization_file(f"{NSIDC_REDUCED_TRAINING}/normalization_constants_train.csv")
    num_realizations = 14
    trainloader = make_dataloader(NSIDC_REDUCED_TRAINING, split = 'train', mode = config['mode'], batch_size = num_realizations, shuffle = False)

    model_path = sorted(list(pathlib.Path(f"{OUTPUT_ROOT}/models/{config['model_name']}/").glob('*last.ckpt')), key = sort_by_epoch)[-1]

    print(f"Loaded model {model_path}")
    model = LitDiffusionEDM.load_from_checkpoint( model_path,
        config = config
    ).eval().to(device)

    
    with open(f"{NSIDC_REDUCED_TRAINING}/zarr-train/SRSample_{config['mode']}.zarr/labels/zarr.json") as fp:
        prog_bar = tqdm(trainloader, total = int(json.load(fp)["shape"][0] / num_realizations))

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


    executor = ThreadPoolExecutor(max_workers = num_realizations)
    pending = []

    with torch.no_grad():
        # counter = 0
        for metadata, sample_12, sample_6, target_12, target_6 in prog_bar:
            prog_bar.set_description(f"Predicting {metadata[0]}")

            metadata = [str(m.item()) for m in metadata]

            # if yyyy_str not in metadata:
                # continue

            # Skip existing preds
            if os.path.isfile(f"{config['path_output']}/predictions/{config['mode']}/{config['model_name']}/{metadata[0][:4]}/{metadata[0][4:6]}/{metadata[0][6:8]}/SR-AMSRSSMI_nh-PS-125_{metadata[0][:4]}{metadata[0][4:6]}{metadata[0][6:8]}12.nc"):
                continue

            sample_12 = sample_12.float().to(device)
            sample_6 = sample_6.float().to(device)

            pred_lr, pred_hr = model.predict_batch(sample_12,
                                                 sample_6,
                                                 sampler = MultiResHeunStochasticSampler(),
                                                 n_inference_steps = 80
                                                )

            predicted_amsr19v = (pred_lr[:, 0] * norm_constants.loc[f"amsr_tb19v", 'std_values'] + norm_constants.loc[f"amsr_tb19v", 'mean_values']).cpu().detach().numpy()
            predicted_amsr19h = (pred_lr[:, 1] * norm_constants.loc[f"amsr_tb19h", 'std_values'] + norm_constants.loc[f"amsr_tb19h", 'mean_values']).cpu().detach().numpy()
            predicted_amsr23v = (pred_lr[:, 2] * norm_constants.loc[f"amsr_tb23v", 'std_values'] + norm_constants.loc[f"amsr_tb23v", 'mean_values']).cpu().detach().numpy()
            predicted_amsr37v = (pred_lr[:, 3] * norm_constants.loc[f"amsr_tb37v", 'std_values'] + norm_constants.loc[f"amsr_tb37v", 'mean_values']).cpu().detach().numpy()
            predicted_amsr89v = (pred_hr[:, 0] * norm_constants.loc[f"amsr_tb89v", 'std_values'] + norm_constants.loc[f"amsr_tb89v", 'mean_values']).cpu().detach().numpy()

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

            for idx, date in enumerate(metadata):
                future = executor.submit(
                    write_full_output_nc,
                    predicted_amsr19v[idx:idx+1],
                    predicted_amsr19h[idx:idx+1],
                    predicted_amsr23v[idx:idx+1],
                    predicted_amsr37v[idx:idx+1],
                    predicted_amsr89v[idx:idx+1],
                    date,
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

            pending = [f for f in pending if not f.done()]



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
