import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import os
import glob
import zarr
import re

import numpy as np
from datetime import datetime, timedelta
from tqdm import tqdm
from netCDF4 import Dataset

from config.paths import NSIDC_HR_DATA_ROOT, NSIDC_PAIRED_DATA_HR, NSIDC_CDR, NSIDC_HR_2009_ROOT, NSIDC_TRAIN_F18, NSIDC_TRAIN_F17, NSIDC_TRAIN_F13, NSIDC_TRAIN_F13F17

def filter_by_date_range(paths, range_strs):
    outer = []
    for range_str in range_strs:
        range_start, range_end = range_str.split('-')
        start = datetime.strptime(range_start, "%Y%m%d").date()
        end = datetime.strptime(range_end, "%Y%m%d").date()

        out = []
        for p in paths:
            m = re.search(r'(\d{8})', p)
            if not m:
                continue

            file_date = datetime.strptime(m.group(1), "%Y%m%d").date()
            if start <= file_date <= end:
                out.append(p)

        outer.extend(out)

    return outer

def create_zarr_fold(samples, ZARR_PATH, INPUT_VARS, TARGET_VARS, height, width, height_89, width_89):

    input_vars_lr = INPUT_VARS[:-2]
    input_vars_hr = INPUT_VARS[-2:]

    target_vars_lr = TARGET_VARS[:-2]
    target_vars_hr = TARGET_VARS[-2:]


    num_fields_lr = int(len(input_vars_lr) + len(target_vars_lr))
    num_fields_hr = int(len(input_vars_hr) + len(target_vars_hr))

    zarr_store = zarr.open(ZARR_PATH, mode='w')
    zarr_samples_lr = zarr_store.create_array("samples_12.5km", shape = (len(samples), num_fields_lr, height, width), chunks = (1, num_fields_lr, height, width), dtype = 'float32')
    zarr_samples_hr = zarr_store.create_array("samples_6.25km", shape = (len(samples), num_fields_hr, height_89, width_89), chunks = (1, num_fields_hr, height_89, width_89), dtype = 'float32')
    zarr_labels = zarr_store.create_array("labels", shape = (len(samples), ), chunks = (1, ), dtype = 'int')

    for i, sample in enumerate(tqdm(samples)):
        yyyymmdd = f"{sample[-13:-5]}"

        with Dataset(sample, 'r') as nc:
            input_arrays_lr = np.stack([np.array(nc.variables[var][:]) for var in input_vars_lr])
            input_arrays_hr = np.stack([np.array(nc.variables[var][:]) for var in input_vars_hr])

            target_arrays_lr = np.stack([np.array(nc.variables[var][:]) for var in target_vars_lr])
            target_arrays_hr = np.stack([np.array(nc.variables[var][:]) for var in target_vars_hr])

        zarr_samples_lr[i:i+1] = np.expand_dims(np.concatenate([input_arrays_lr, target_arrays_lr], axis = 0), axis = 0)
        zarr_samples_hr[i:i+1] = np.expand_dims(np.concatenate([input_arrays_hr, target_arrays_hr], axis = 0), axis = 0)
        zarr_labels[i] = yyyymmdd

def create_notarget_zarr_fold(samples, ZARR_PATH, INPUT_VARS, height, width, height_89, width_89):

    input_vars_lr = INPUT_VARS[:-2]
    input_vars_hr = INPUT_VARS[-2:]

    num_fields_lr = int(len(input_vars_lr))
    num_fields_hr = int(len(input_vars_hr))

    zarr_store = zarr.open(ZARR_PATH, mode='w')
    zarr_samples_lr = zarr_store.create_array("samples_12.5km", shape = (len(samples), num_fields_lr, height, width), chunks = (1, num_fields_lr, height, width), dtype = 'float32')
    zarr_samples_hr = zarr_store.create_array("samples_6.25km", shape = (len(samples), num_fields_hr, height_89, width_89), chunks = (1, num_fields_hr, height_89, width_89), dtype = 'float32')
    zarr_labels = zarr_store.create_array("labels", shape = (len(samples), ), chunks = (1, ), dtype = 'int')

    for i, sample in enumerate(tqdm(samples)):
        yyyymmdd = f"{sample[-13:-5]}"

        with Dataset(sample, 'r') as nc:
            input_arrays_lr = np.stack([np.array(nc.variables[var][:]) for var in input_vars_lr])
            input_arrays_hr = np.stack([np.array(nc.variables[var][:]) for var in input_vars_hr])


        zarr_samples_lr[i:i+1] = np.expand_dims(input_arrays_lr, axis = 0)
        zarr_samples_hr[i:i+1] = np.expand_dims(input_arrays_hr, axis = 0)
        zarr_labels[i] = yyyymmdd

def create_notarget_no89_zarr_fold(samples, ZARR_PATH, INPUT_VARS, height, width):
    input_vars = INPUT_VARS

    num_fields = int(len(input_vars))

    zarr_store = zarr.open(ZARR_PATH, mode='w')
    zarr_samples = zarr_store.create_array("samples_12.5km", shape = (len(samples), num_fields, height, width), chunks = (1, num_fields, height, width), dtype = 'float32')
    zarr_labels = zarr_store.create_array("labels", shape = (len(samples), ), chunks = (1, ), dtype = 'int')

    for i, sample in enumerate(tqdm(samples)):
        yyyymmdd = f"{sample[-13:-5]}"

        with Dataset(sample, 'r') as nc:
            input_arrays = np.stack([np.array(nc.variables[var][:]) for var in input_vars])


        zarr_samples[i:i+1] = np.expand_dims(input_arrays, axis = 0)
        zarr_labels[i] = yyyymmdd

def main():
    idx = int(sys.argv[1]) - 1
    mode = "19-23-37-89"

    train_dataset_size = sys.argv[2]

    TARGET_DICT = {
        "all": NSIDC_HR_DATA_ROOT,
        "reduced": NSIDC_HR_2009_ROOT,  # This  covers f17 + f18
        "f13": NSIDC_TRAIN_F13,
        "f13+f17": NSIDC_TRAIN_F13F17,
        "f17": NSIDC_TRAIN_F17,
        "f18": NSIDC_TRAIN_F18,
    }

    TARGET_DIRECTORY = TARGET_DICT.get(train_dataset_size, "all")

    os.makedirs(NSIDC_HR_DATA_ROOT, exist_ok = True)

    INPUT_VARS = ["ssmi_tb19v", "ssmi_tb19h", "ssmi_tb23v", "ssmi_tb37v", "ssmi_nanmask_1937", "ssmi_tb89v", "ssmi_nanmask_89"]
    TARGET_VARS = ["amsr_tb19v", "amsr_tb19h", "amsr_tb23v", "amsr_tb37v", "amsr_nanmask_1937", "amsr_tb89v", "amsr_nanmask_89"]

    ZARR_TRAIN = f"{TARGET_DIRECTORY}/zarr-train/SRSample_{mode}.zarr"
    ZARR_VAL = f"{TARGET_DIRECTORY}/zarr-validation/SRSample_{mode}.zarr"
    ZARR_TEST =f"{TARGET_DIRECTORY}/zarr-test/SRSample_{mode}.zarr"
    ZARR_CDR = f"{TARGET_DIRECTORY}/zarr-cdr/SRSample_{mode}.zarr"
    ZARR_CDR_NO89 = f"{TARGET_DIRECTORY}/zarr-cdr-no89/SRSample_{mode[:-3]}.zarr"

    folds = [ZARR_TRAIN, ZARR_VAL, ZARR_TEST, ZARR_CDR, ZARR_CDR_NO89]

    if train_dataset_size == "reduced":
        date_ranges = [['20090101-20221231'], ['20230101-20231231'], ['20030101-20081231', '20240101-20241231'], ['19920101-20021231'], ['19870101-20021231']]

    if train_dataset_size == "f13":
        date_ranges = [['20040101-20061231'], ['20230101-20231231'], ['20030101-20031231', '20070101-20221231', '20240101-20241231'], ['19920101-20021231'], ['19870101-20021231']]

    if train_dataset_size == "f17":
        date_ranges = [['20070101-20161231'], ['20230101-20231231'], ['20030101-20061231', '20170101-20221231', '20240101-20241231'], ['19920101-20021231'], ['19870101-20021231']]

    if train_dataset_size == "f13+f17":
        date_ranges = [['20040101-20161231'], ['20230101-20231231'], ['20030101-20031231', '20170101-20221231', '20240101-20241231'], ['19920101-20021231'], ['19870101-20021231']]

    if train_dataset_size == "f18":
        date_ranges = [['20170101-20221231'], ['20230101-20231231'], ['20030101-20161231', '20240101-20241231'], ['19920101-20021231'], ['19870101-20021231']]

    else:
        date_ranges = [['20040101-20221231'], ['20230101-20231231'], ['20030101-20031231', '20240101-20241231'], ['19920101-20021231', '20111005-20120701'], ['19870101-20021231']]

    fold = folds[idx]
    date_range = date_ranges[idx]

    if idx < 3:
        files = sorted(glob.glob(os.path.join(NSIDC_PAIRED_DATA_HR, "**", "*.nc"), recursive = True))

    elif idx == 3:
        files = sorted(glob.glob(os.path.join(NSIDC_CDR, "**", "ssmi_nh*.nc"), recursive = True))

    else:
        files = sorted(glob.glob(os.path.join(NSIDC_CDR, "**", "ssmi_no89_nh*.nc"), recursive = True))

    files = filter_by_date_range(files, date_range)

    if idx < 3:
        create_zarr_fold(files, fold, INPUT_VARS, TARGET_VARS, height = 896, width = 608, height_89 = 1792, width_89 = 1216)

    elif idx == 3:
        create_notarget_zarr_fold(files, fold, INPUT_VARS, height = 896, width = 608, height_89 = 1792, width_89 = 1216)

    else:
        create_notarget_no89_zarr_fold(files, fold, INPUT_VARS[:-2], height = 896, width = 608)

if __name__ == "__main__":
    main()
