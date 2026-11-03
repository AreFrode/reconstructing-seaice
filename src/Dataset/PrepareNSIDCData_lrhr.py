import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import os
import pickle
import numpy as np
import xarray as xr

from tqdm import tqdm
from netCDF4 import Dataset
from datetime import datetime, timedelta
from scipy.interpolate import griddata
from config.paths import NSIDC_RAW_DATA, NSIDC_PAIRED_DATA_HR
from PrepareNSIDCData import fill_nans

def WriteValidPaths(THREDDS_PATH, PATH_OUTPUT):
    retrieval_paths_amsr_12 = []
    retrieval_paths_amsr_6 = []

    retrieval_paths_ssmi_12 = []
    retrieval_paths_ssmi_6 = []

    retrieval_paths_amsr_12.extend(FetchProductList12(
        product_key = 'amsr-aq',
        FN_STRING = 'AMSR_UE_L3_SeaIce12km_B04_yyyymmdd.nc',
        start_year = '2002',
        start_month = '06',
        start_day = '01',
        end_year = '2011',
        end_month = '10',
        end_day = '31',
        ignore_missing=False,
        THREDDS_PATH = THREDDS_PATH,
    ))

    retrieval_paths_amsr_6.extend(FetchProductList6(
        product_key = 'amsr-aq',
        FN_STRING = 'AMSR_UE_L3_SeaIce6km_B04_yyyymmdd.nc',
        start_year = '2002',
        start_month = '06',
        start_day = '01',
        end_year = '2011',
        end_month = '10',
        end_day = '31',
        ignore_missing=False,
        THREDDS_PATH = THREDDS_PATH,
    ))

    retrieval_paths_amsr_12.extend(FetchProductList12( product_key = 'amsr2-gw1',
        FN_STRING = "AMSR_U2_L3_SeaIce12km_B04_yyyymmdd.nc",
        start_year = '2012',
        start_month = '07',
        start_day='01',
        end_year = '2025',
        end_month = '08',
        end_day = '31',
        ignore_missing=False,
        THREDDS_PATH = THREDDS_PATH,
    ))

    retrieval_paths_amsr_6.extend(FetchProductList6( product_key = 'amsr2-gw1',
        FN_STRING = "AMSR_U2_L3_SeaIce6km_B04_yyyymmdd.nc",
        start_year = '2012',
        start_month = '07',
        start_day='01',
        end_year = '2025',
        end_month = '08',
        end_day = '31',
        ignore_missing=False,
        THREDDS_PATH = THREDDS_PATH,
    ))

    with open(f"{PATH_OUTPUT}/valid_amsr_12_paths.txt", 'w') as outfile:
        for path in retrieval_paths_amsr_12:
            outfile.write(f"{path}\n")

    with open(f"{PATH_OUTPUT}/valid_amsr_6_paths.txt", 'w') as outfile:
        for path in retrieval_paths_amsr_6:
            outfile.write(f"{path}\n")

    retrieval_paths_ssmi_12.extend(FetchProductList12(
        product_key= 'ssmi-f13',
        FN_STRING = 'NSIDC0001_TB_PS_N_F13_25km_yyyymmdd_v6.0.nc',
        start_year='2002',
        start_month='06',
        start_day='01',
        end_year='2006',
        end_month='12',
        end_day='31',
        THREDDS_PATH=THREDDS_PATH,
    ))

    retrieval_paths_ssmi_6.extend(FetchProductList6(
        product_key= 'ssmi-f13',
        FN_STRING = 'NSIDC0001_TB_PS_N_F13_12.5km_yyyymmdd_v6.0.nc',
        start_year='2002',
        start_month='06',
        start_day='01',
        end_year='2006',
        end_month='12',
        end_day='31',
        THREDDS_PATH=THREDDS_PATH,
    ))

    retrieval_paths_ssmi_12.extend(FetchProductList12(
        product_key='ssmis-f17',
        FN_STRING = 'NSIDC0001_TB_PS_N_F17_25km_yyyymmdd_v6.0.nc',
        start_year='2007',
        start_month='01',
        start_day='01',
        end_year='2016',
        end_month='12',
        end_day='31',
        THREDDS_PATH=THREDDS_PATH,
    ))

    retrieval_paths_ssmi_6.extend(FetchProductList6(
        product_key='ssmis-f17',
        FN_STRING = 'NSIDC0001_TB_PS_N_F17_12.5km_yyyymmdd_v6.0.nc',
        start_year='2007',
        start_month='01',
        start_day='01',
        end_year='2016',
        end_month='12',
        end_day='31',
        THREDDS_PATH=THREDDS_PATH,
    ))

    retrieval_paths_ssmi_12.extend(FetchProductList12(
        product_key='ssmis-f18',
        FN_STRING = 'NSIDC0001_TB_PS_N_F18_25km_yyyymmdd_v6.0.nc',
        start_year='2017',
        start_month='01',
        start_day='01',
        end_year='2025',
        end_month='08',
        end_day='31',
        THREDDS_PATH=THREDDS_PATH,
    ))
    
    retrieval_paths_ssmi_6.extend(FetchProductList6(
        product_key='ssmis-f18',
        FN_STRING = 'NSIDC0001_TB_PS_N_F18_12.5km_yyyymmdd_v6.0.nc',
        start_year='2017',
        start_month='01',
        start_day='01',
        end_year='2025',
        end_month='08',
        end_day='31',
        THREDDS_PATH=THREDDS_PATH,
    ))

    with open(f"{PATH_OUTPUT}/valid_ssmi_12_paths.txt", 'w') as outfile:
        for path in retrieval_paths_ssmi_12:
            outfile.write(f"{path}\n")

    with open(f"{PATH_OUTPUT}/valid_ssmi_6_paths.txt", 'w') as outfile:
        for path in retrieval_paths_ssmi_6:
            outfile.write(f"{path}\n")


def get_var(nc, names):
    out_var = None
    for name in names:
        if name in nc.variables:
            out_var = name

    return nc[out_var]

def FetchProductList12(product_key, FN_STRING, start_year, start_month, start_day, end_year, end_month, end_day, ignore_missing = True, THREDDS_PATH = None, missing_value_threshold = 0.2):
    paths = []

    start_datetime = datetime.strptime(
        f"{start_year}{start_month}{start_day}", "%Y%m%d")
    end_datetime = datetime.strptime(
        f"{end_year}{end_month}{end_day}", "%Y%m%d")

    datetime_diff = end_datetime - start_datetime
    prog_bar = tqdm(range(datetime_diff.days + 1))

    for i in prog_bar:
        current_datetime = start_datetime + timedelta(days=i)
        prog_bar.set_description(f"{current_datetime=}")

        current_file_path = f"{THREDDS_PATH}/{product_key}/{current_datetime.year}/{current_datetime.month:02d}/{FN_STRING.replace("yyyymmdd", current_datetime.strftime('%Y%m%d'))}"

        try:
            with Dataset(current_file_path, 'r') as src:
                tb19v = src.variables['tb19v'][0]
                tb19h = src.variables['tb19h'][0]
                
                # This has to be used, since the channel is not named equally between SSMI and AMSR
                tb23v = get_var(src, ('tb23v', 'tb22v'))[0]
                tb37v = src.variables['tb37v'][0]

            # Disregard scenes with more than 20% missing values
            max_missing_fraction = missing_value_threshold
            if (np.ma.count_masked(tb19v) / tb19v.size > max_missing_fraction or np.ma.count_masked(tb19h) / tb19h.size > max_missing_fraction or np.ma.count_masked(tb23v) / tb23v.size > max_missing_fraction or np.ma.count_masked(tb37v) / tb37v.size > max_missing_fraction) and ignore_missing:
                print(f'{current_datetime.strftime('%Y%m%d')}: {np.ma.count_masked(tb19v) / tb19v.size} 19v GHz or {np.ma.count_masked(tb19h) / tb19h.size} 19h GHz or {np.ma.count_masked(tb23v) / tb23v.size} 23v GHz or {np.ma.count_masked(tb37v) / tb37v.size} 37v GHz. Insufficient fraction of valid points')
                continue

        except OSError:
            print('File not found')
            continue

        except KeyError:
            print('Key not found')
            continue
        
        paths.append(current_file_path)

    return paths

def FetchProductList6(product_key, FN_STRING, start_year, start_month, start_day, end_year, end_month, end_day, ignore_missing = True, THREDDS_PATH = None, missing_value_threshold = 0.2):
    paths = []

    start_datetime = datetime.strptime(
        f"{start_year}{start_month}{start_day}", "%Y%m%d")
    end_datetime = datetime.strptime(
        f"{end_year}{end_month}{end_day}", "%Y%m%d")

    datetime_diff = end_datetime - start_datetime
    prog_bar = tqdm(range(datetime_diff.days + 1))

    for i in prog_bar:
        current_datetime = start_datetime + timedelta(days=i)
        prog_bar.set_description(f"{current_datetime=}")

        current_file_path = f"{THREDDS_PATH}/{product_key}/{current_datetime.year}/{current_datetime.month:02d}/{FN_STRING.replace("yyyymmdd", current_datetime.strftime('%Y%m%d'))}"

        try:
            with Dataset(current_file_path, 'r') as src:
                tb89v = src.variables['tb89v'][0]
                

            # Disregard scenes with more than 20% missing values
            max_missing_fraction = missing_value_threshold
            if (np.ma.count_masked(tb89v) / tb89v.size > max_missing_fraction) and ignore_missing:
                print(f'{current_datetime.strftime('%Y%m%d')}: {np.ma.count_masked(tb89v) / tb89v.size} 89v GHz. Insufficient fraction of valid points')
                continue

        except OSError:
            print('File not found')
            continue

        except KeyError:
            print('Key not found')
            continue
        
        paths.append(current_file_path)

    return paths


def FindMatchingPairs(amsr_12_list, amsr_6_list, ssmi_12_list, ssmi_6_list, root_path):
    start_datetime = datetime(2003, 1, 1)
    end_datetime = datetime(2025, 8, 31)
    delta = timedelta(days = 1)


    sample_dict = {}
    current_datetime = start_datetime

    while current_datetime <= end_datetime:
        print(f"{current_datetime}", end = '\r')

        dt_str = f"{current_datetime.strftime('%Y%m%d')}"
        sample_dict[dt_str] = []

        for entry in amsr_12_list:
            if dt_str in entry:
                sample_dict[dt_str].append(entry)

        for entry in amsr_6_list:
            if dt_str in entry:
                sample_dict[dt_str].append(entry)

        for entry in ssmi_12_list:
            if dt_str in entry:
                sample_dict[dt_str].append(entry)

        for entry in ssmi_6_list:
            if dt_str in entry:
                sample_dict[dt_str].append(entry)


        # print(f"{sample_dict[dt_str]=}")
        current_datetime += delta

    filtered_dict = {k: v for k, v in sample_dict.items() if len(v) == 4}

    print(f"{len(sample_dict)=}")
    print(f"{len(filtered_dict)=}")

    return filtered_dict

        
def store_full(samples, PATH_OUTPUT):
    # print(samples_train)
    for i, sample in enumerate(tqdm(samples.items())):
        with xr.open_dataset(sample[1][0], engine = 'netcdf4') as nc_amsr_12, xr.open_dataset(sample[1][1], engine = 'netcdf4') as nc_amsr_6, xr.open_dataset(sample[1][2], engine = 'netcdf4') as nc_ssmi_12, xr.open_dataset(sample[1][3], engine = 'netcdf4') as nc_ssmi_6:


            # nc_amsr_tb37v = fill_polehole(nc_amsr['tb37v'][0, y_start:y_end, x_start:x_end])

            # When extracting nan-mask, assume that all fields from one sensor share nans
            nc_amsr_nanmask_12 = xr.DataArray(nc_amsr_12.tb37v.isnull()[0].values, dims = ['yc', 'xc'])
            nc_amsr_nanmask_6 = xr.DataArray(nc_amsr_6.tb89v.isnull()[0].values, dims = ['yc_6km', 'xc_6km'])
            nc_ssmi_nanmask1937 = xr.DataArray(nc_ssmi_12.tb37v.isnull()[0].values, dims = ['yc', 'xc'])
            nc_ssmi_nanmask89 = xr.DataArray(nc_ssmi_6.tb89v.isnull()[0].values, dims = ['yc_6km', 'xc_6km'])

            nc_amsr_tb19v = fill_nans(nc_amsr_12.tb19v[0])
            nc_amsr_tb19h = fill_nans(nc_amsr_12.tb19h[0])
            nc_ssmi_tb19v = fill_nans(nc_ssmi_12.tb19v[0])
            nc_ssmi_tb19h = fill_nans(nc_ssmi_12.tb19h[0])

            nc_amsr_tb23v = fill_nans(nc_amsr_12.tb23v[0])
            nc_amsr_tb37v = fill_nans(nc_amsr_12.tb37v[0])
            nc_ssmi_tb23v = fill_nans(nc_ssmi_12.tb22v[0])
            nc_ssmi_tb37v = fill_nans(nc_ssmi_12.tb37v[0])

            nc_amsr_tb89v = fill_nans(nc_amsr_6.tb89v[0])
            nc_amsr_tb89v = nc_amsr_tb89v.rename({d: f"{d}_6km" for d in nc_amsr_tb89v.dims})
            nc_ssmi_tb89v = fill_nans(nc_ssmi_6.tb89v[0])
            nc_ssmi_tb89v = nc_ssmi_tb89v.rename({d: f"{d}_6km" for d in nc_ssmi_tb89v.dims})

        combined = xr.Dataset(
            {
                'amsr_tb19v': nc_amsr_tb19v,
                'amsr_tb19h': nc_amsr_tb19h,
                'amsr_tb23v': nc_amsr_tb23v,
                'amsr_tb37v': nc_amsr_tb37v,
                'amsr_tb89v': nc_amsr_tb89v,

                'ssmi_tb19v': nc_ssmi_tb19v,
                'ssmi_tb19h': nc_ssmi_tb19h,
                'ssmi_tb23v': nc_ssmi_tb23v,
                'ssmi_tb37v': nc_ssmi_tb37v,
                'ssmi_tb89v': nc_ssmi_tb89v,

                'amsr_nanmask_1937': nc_amsr_nanmask_12,
                'amsr_nanmask_89': nc_amsr_nanmask_6,
                'ssmi_nanmask_1937': nc_ssmi_nanmask1937,
                'ssmi_nanmask_89': nc_ssmi_nanmask89,
            }
        )

        # nan_mask = np.isnan(combined.amsr_tb37v) | np.isnan(combined.ssmi_tb37v)

        # combined = combined.where(~nan_mask, 0)

        # combined['lsmask'] = (('yc', 'xc'), nan_mask.values.astype(int))

        yyyymmdd = str(sample[0])
        os.makedirs(f"{PATH_OUTPUT}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/", exist_ok=True)

        combined.to_netcdf(f"{PATH_OUTPUT}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/amsrssmi_nh-PS-125_{yyyymmdd}12.nc")


def main():
    os.makedirs(NSIDC_PAIRED_DATA_HR, exist_ok=True)

    valid_amsr_12_paths = f"{NSIDC_PAIRED_DATA_HR}/valid_amsr_12_paths.txt"
    valid_amsr_6_paths = f"{NSIDC_PAIRED_DATA_HR}/valid_amsr_6_paths.txt"
    valid_ssmi_12_paths = f"{NSIDC_PAIRED_DATA_HR}/valid_ssmi_12_paths.txt"
    valid_ssmi_6_paths = f"{NSIDC_PAIRED_DATA_HR}/valid_ssmi_6_paths.txt"

    if not os.path.exists(valid_amsr_12_paths) and not os.path.exists(valid_ssmi_12_paths):
        WriteValidPaths(NSIDC_RAW_DATA, NSIDC_PAIRED_DATA_HR)

    with open(valid_amsr_12_paths, 'r') as famsr12, open(valid_amsr_6_paths, 'r') as famsr6,open(valid_ssmi_12_paths, 'r') as fssmi12, open(valid_ssmi_6_paths, 'r') as fssmi6:
        amsr_12_paths = [line.rstrip() for line in famsr12]
        amsr_6_paths = [line.rstrip() for line in famsr6]
        ssmi_12_paths = [line.rstrip() for line in fssmi12]
        ssmi_6_paths = [line.rstrip() for line in fssmi6]

    try:
        with open(f"{NSIDC_PAIRED_DATA_HR}/valid_samples.p", "rb") as fp:
            matching_file_pairs = pickle.load(fp)

    except FileNotFoundError:
        matching_file_pairs = FindMatchingPairs(amsr_12_paths,
                                                amsr_6_paths,
                                                ssmi_12_paths,
                                                ssmi_6_paths,
                                                NSIDC_RAW_DATA)

        with open(f"{NSIDC_PAIRED_DATA_HR}/valid_samples.p", "wb") as fp:
            pickle.dump(matching_file_pairs, fp, protocol = pickle.HIGHEST_PROTOCOL)
    
    store_full(matching_file_pairs, NSIDC_PAIRED_DATA_HR)


if __name__ == "__main__":
    main()
