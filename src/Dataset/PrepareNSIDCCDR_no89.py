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
from config.paths import NSIDC_RAW_DATA, NSIDC_CDR


def WriteValidPaths(RAW_PATH, PATH_OUTPUT):
    retrieval_paths_ssmi = []

    retrieval_paths_ssmi.extend(FetchProductList12(
        product_key='ssmi-f8',
        FN_STRING='NSIDC0001_TB_PS_N_F08_25km_yyyymmdd_v6.0.nc',
        start_year='1987',
        start_month='07',
        start_day='09',
        end_year='1991',
        end_month='12',
        end_day='31',
        THREDDS_PATH=RAW_PATH,
        missing_value_threshold=0.3
    ))

    retrieval_paths_ssmi.extend(FetchProductList12(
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

    retrieval_paths_ssmi.extend(FetchProductList12(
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

    with open(f"{PATH_OUTPUT}/valid_ssmi_paths.txt", 'w') as outfile:
        for path in retrieval_paths_ssmi:
            outfile.write(f"{path}\n")


def store_reduced(samples, PATH_OUTPUT):
    for i, sample in enumerate(tqdm(samples)):
        with xr.open_dataset(sample, engine = 'netcdf4') as nc_ssmi:
            nc_ssmi_nanmask1937 = xr.DataArray(nc_ssmi.tb37v.isnull()[0].values, dims = ['yc', 'xc'])

            nc_ssmi_tb19v = fill_nans(nc_ssmi.tb19v[0])
            nc_ssmi_tb19h = fill_nans(nc_ssmi.tb19h[0])

            nc_ssmi_tb23v = fill_nans(nc_ssmi.tb22v[0])
            nc_ssmi_tb37v = fill_nans(nc_ssmi.tb37v[0])

        combined = xr.Dataset(
            {
                'ssmi_tb19v': nc_ssmi_tb19v,
                'ssmi_tb19h': nc_ssmi_tb19h,
                'ssmi_tb23v': nc_ssmi_tb23v,
                'ssmi_tb37v': nc_ssmi_tb37v,

                'ssmi_nanmask_1937': nc_ssmi_nanmask1937,
            }
        )

        yyyymmdd = str(sample[-16:-8])

        os.makedirs(f"{PATH_OUTPUT}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/", exist_ok=True)

        combined.to_netcdf(f"{PATH_OUTPUT}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/ssmi_no89_nh-PS-125_{yyyymmdd}12.nc")

def main():
    os.makedirs(NSIDC_CDR, exist_ok = True)

    valid_ssmi_paths = f"{NSIDC_CDR}/valid_ssmi_paths.txt"

    if not os.path.exists(valid_ssmi_paths):
        WriteValidPaths(NSIDC_RAW_DATA, NSIDC_CDR)

    with open(valid_ssmi_paths, 'r') as fssmi:
        ssmi_paths = [line.rstrip() for line in fssmi]

    store_reduced(ssmi_paths, NSIDC_CDR)

if __name__ == "__main__":
    main()