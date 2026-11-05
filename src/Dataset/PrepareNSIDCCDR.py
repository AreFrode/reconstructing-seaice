import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import os
import pickle
import xarray as xr
from tqdm import tqdm
from datetime import datetime, timedelta

from PrepareNSIDCData_lrhr import FetchProductList12, FetchProductList6, fill_nans
from config.paths import NSIDC_RAW_DATA, NSIDC_CDR, NOWWIND_NSIDC_RAW_DATA


def WriteValidPaths(RAW_PATH, PATH_OUTPUT):
    retrieval_paths_ssmi_12 = []
    retrieval_paths_ssmi_6 = []

    retrieval_paths_ssmi_12.extend(FetchProductList12(
        product_key='ssmi-f11',
        FN_STRING='NSIDC0001_TB_PS_N_F11_25km_yyyymmdd_v6.0.nc',
        start_year='1992',
        start_month='01',
        start_day='01',
        end_year='1995',
        end_month='05',
        end_day='31',
        THREDDS_PATH=RAW_PATH,
        missing_value_threshold=0.3
    ))

    retrieval_paths_ssmi_6.extend(FetchProductList6(
        product_key='ssmi-f11',
        FN_STRING='NSIDC0001_TB_PS_N_F11_12.5km_yyyymmdd_v6.0.nc',
        start_year='1992',
        start_month='01',
        start_day='01',
        end_year='1995',
        end_month='05',
        end_day='31',
        THREDDS_PATH=RAW_PATH,
        missing_value_threshold=0.3
    ))

    retrieval_paths_ssmi_12.extend(FetchProductList12(
        product_key='ssmi-f13',
        FN_STRING='NSIDC0001_TB_PS_N_F13_25km_yyyymmdd_v6.0.nc',
        start_year='1995',
        start_month='06',
        start_day='01',
        end_year='2002',
        end_month='12',
        end_day='31',
        THREDDS_PATH=RAW_PATH,
        missing_value_threshold=0.3,
    ))

    retrieval_paths_ssmi_6.extend(FetchProductList6(
        product_key='ssmi-f13',
        FN_STRING='NSIDC0001_TB_PS_N_F13_12.5km_yyyymmdd_v6.0.nc',
        start_year='1995',
        start_month='06',
        start_day='01',
        end_year='2002',
        end_month='12',
        end_day='31',
        THREDDS_PATH=RAW_PATH,
        missing_value_threshold=0.3
    ))

    retrieval_paths_ssmi_12.extend(FetchProductList12(
        product_key='ssmis-f17',
        FN_STRING='NSIDC0001_TB_PS_N_F17_25km_yyyymmdd_v6.0.nc',
        start_year='2011',
        start_month='10',
        start_day='05',
        end_year='2012',
        end_month='07',
        end_day='01',
        THREDDS_PATH=RAW_PATH,
        missing_value_threshold=0.3
    ))

    retrieval_paths_ssmi_6.extend(FetchProductList6(
        product_key='ssmis-f17',
        FN_STRING='NSIDC0001_TB_PS_N_F17_12.5km_yyyymmdd_v6.0.nc',
        start_year='2011',
        start_month='10',
        start_day='05',
        end_year='2012',
        end_month='07',
        end_day='01',
        THREDDS_PATH=RAW_PATH,
        missing_value_threshold=0.3
    ))

    with open(f"{PATH_OUTPUT}/valid_ssmi_12_paths.txt", 'w') as outfile:
        for path in retrieval_paths_ssmi_12:
            outfile.write(f"{path}\n")

    with open(f"{PATH_OUTPUT}/valid_ssmi_6_paths.txt", 'w') as outfile:
        for path in retrieval_paths_ssmi_6:
            outfile.write(f"{path}\n")


def store_reduced(samples, PATH_OUTPUT):
    for i, sample in enumerate(tqdm(samples.items())):
        yyyymmdd = str(sample[0])

        # Skip existing files
        if os.path.exists(f"{PATH_OUTPUT}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/ssmi_nh-PS-125_{yyyymmdd}12.nc"):
            continue

        with xr.open_dataset(sample[1][0], engine = 'netcdf4') as nc_ssmi_12, xr.open_dataset(sample[1][1], engine = 'netcdf4') as nc_ssmi_6:
            nc_ssmi_nanmask1937 = xr.DataArray(nc_ssmi_12.tb37v.isnull()[0].values, dims = ['yc', 'xc'])
            nc_ssmi_nanmask89 = xr.DataArray(nc_ssmi_6.tb89v.isnull()[0].values, dims = ['yc_6km', 'xc_6km'])

            nc_ssmi_tb19v = fill_nans(nc_ssmi_12.tb19v[0])
            nc_ssmi_tb19h = fill_nans(nc_ssmi_12.tb19h[0])

            nc_ssmi_tb23v = fill_nans(nc_ssmi_12.tb22v[0])
            nc_ssmi_tb37v = fill_nans(nc_ssmi_12.tb37v[0])

            nc_ssmi_tb89v = fill_nans(nc_ssmi_6.tb89v[0])
            nc_ssmi_tb89v = nc_ssmi_tb89v.rename({d: f"{d}_6km" for d in nc_ssmi_tb89v.dims})

        combined = xr.Dataset(
            {
                'ssmi_tb19v': nc_ssmi_tb19v,
                'ssmi_tb19h': nc_ssmi_tb19h,
                'ssmi_tb23v': nc_ssmi_tb23v,
                'ssmi_tb37v': nc_ssmi_tb37v,
                'ssmi_tb89v': nc_ssmi_tb89v,

                'ssmi_nanmask_1937': nc_ssmi_nanmask1937,
                'ssmi_nanmask_89': nc_ssmi_nanmask89,
            }
        )


        os.makedirs(f"{PATH_OUTPUT}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/", exist_ok=True)

        combined.to_netcdf(f"{PATH_OUTPUT}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/ssmi_nh-PS-125_{yyyymmdd}12.nc")

def FindMatchingPairs(ssmi_12_list, ssmi_6_list):
    start_datetime = datetime(1992, 1, 1)
    end_datetime = datetime(2002, 12, 31)
    delta = timedelta(days = 1)

    sample_dict = {}
    current_datetime = start_datetime

    while current_datetime <= end_datetime:
        print(f"{current_datetime}", end = '\r')

        dt_str = f"{current_datetime.strftime('%Y%m%d')}"
        sample_dict[dt_str] = []

        for entry in ssmi_12_list:
            if dt_str in entry:
                sample_dict[dt_str].append(entry)

        for entry in ssmi_6_list:
            if dt_str in entry:
                sample_dict[dt_str].append(entry)


        # print(f"{sample_dict[dt_str]=}")
        current_datetime += delta

    filtered_dict = {k: v for k, v in sample_dict.items() if len(v) == 2}

    print(f"{len(sample_dict)=}")
    print(f"{len(filtered_dict)=}")

    return filtered_dict

def main():
    os.makedirs(NSIDC_CDR, exist_ok = True)

    valid_ssmi_12_paths = f"{NSIDC_CDR}/valid_ssmi_12_paths.txt"
    valid_ssmi_6_paths = f"{NSIDC_CDR}/valid_ssmi_6_paths.txt"

    if not os.path.exists(valid_ssmi_12_paths) and not os.path.exists(valid_ssmi_6_paths):
        WriteValidPaths(NOWWIND_NSIDC_RAW_DATA, NSIDC_CDR)

    with open(valid_ssmi_12_paths, 'r') as fssmi12, open(valid_ssmi_6_paths, 'r') as fssmi6:
        ssmi_12_paths = [line.rstrip() for line in fssmi12]
        ssmi_6_paths = [line.rstrip() for line in fssmi6]


    try:
        with open(f"{NSIDC_CDR}/valid_samples.p", "rb") as fp:
            matching_file_pairs = pickle.load(fp)

    except FileNotFoundError:
        matching_file_pairs = FindMatchingPairs(ssmi_12_paths,
                                                ssmi_6_paths)

        with open(f"{NSIDC_CDR}/valid_samples.p", "wb") as fp:
            pickle.dump(matching_file_pairs, fp, protocol=pickle.HIGHEST_PROTOCOL)

    store_reduced(matching_file_pairs, NSIDC_CDR)

if __name__ == "__main__":
    main()