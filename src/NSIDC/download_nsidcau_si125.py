import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import os
import h5py
import netCDF4
import earthaccess

import xarray as xr
import numpy as np
import pandas as pd

from tqdm import tqdm

from datetime import datetime
from config.paths import NSIDC_ROOT, NOWWIND_NSIDC_ROOT


def ensure_login():
    auth = earthaccess.login(strategy = 'netrc', persist = True)
    if auth is None:
        raise RuntimeError("Earthdata login failed")

def he5_to_nc(he5_path, nc_path, gridsize, date_str):
    grid_path = f"/HDFEOS/GRIDS/NpPolarGrid{gridsize}km"
    data_path = f"{grid_path}/Data Fields"

    date = datetime.strptime(date_str, "%Y%m%d")

    RENAME_TABLE = {
        "SI_12km_NH_18H_DAY": "tb19h",
        "SI_12km_NH_18V_DAY": "tb19v",
        "SI_12km_NH_23V_DAY": "tb23v",
        "SI_12km_NH_36H_DAY": "tb37h",
        "SI_12km_NH_36V_DAY": "tb37v",
        "SI_12km_NH_89H_DAY": "tb89h",
        "SI_12km_NH_89V_DAY": "tb89v",
    }

    with h5py.File(he5_path, "r") as h5f, netCDF4.Dataset(nc_path, "w", format = "NETCDF4") as ncf:

        # Set Global Attributes
        root_attrs = dict(h5f.attrs)
        ncf.Conventions         = root_attrs.get("Conventions", "")
        ncf.title               = root_attrs.get("title", "").decode() if isinstance(root_attrs.get("title", ""), bytes) else root_attrs.get("title", "")
        ncf.institution         = root_attrs.get("institution", "").decode() if isinstance(root_attrs.get("institution", ""), bytes) else root_attrs.get("institution", "")
        ncf.source              = root_attrs.get("source", "")
        ncf.references          = root_attrs.get("references", "").decode() if isinstance(root_attrs.get("references", ""), bytes) else root_attrs.get("references", "")
        ncf.history             = root_attrs.get("history", "").decode() if isinstance(root_attrs.get("history", ""), bytes) else root_attrs.get("history", "")
        ncf.geospatial_lat_min  = 0.0
        ncf.geospatial_lat_max  = 90.0
        ncf.geospatial_lon_min  = -180.0
        ncf.geospatial_lon_max  = 180.0
        ncf.time_coverage_start = date.strftime("%Y-%m-%dT00:00:00Z")
        ncf.time_coverage_end   = date.strftime("%Y-%m-%dT23:59:59Z")
        ncf.instruments         = "amsr-aq" if date < datetime(2012, 1, 1) else "amsr2-gw1"



        # Get grid group
        grid_grp = h5f[grid_path]
        data_grp = h5f[data_path]

        lat = grid_grp["lat"][:]
        lon = grid_grp["lon"][:]
        ydim, xdim = lat.shape

        ncf.createDimension("YDim", ydim)
        ncf.createDimension("XDim", xdim)

        # Write lat/lon
        for name, data in [("lat", lat), ("lon", lon)]:
            var = ncf.createVariable(name, data.dtype, ("YDim", "XDim"), zlib = True)
            var[:] = data
            for k, v in grid_grp[name].attrs.items():
                try:
                    var.setncattr(k, v)
                except Exception:
                    pass

        # Write all Data Fields variables
        for varname, ds in data_grp.items():
            if not isinstance(ds, h5py.Dataset):
                continue
            if not varname.endswith("_DAY") or any(channel in varname for channel in ('06', '10', '23H')):  # <-- add this filter, ensure only daily average TBs and only relevant channels are kept
                continue

            fill_value = ds.attrs.get('_FillValue', 0)

            var = ncf.createVariable(
                RENAME_TABLE.get(varname, varname),
                ds.dtype,
                ("YDim", "XDim"),
                zlib = True,
                fill_value = fill_value,
            )

            var[:] = ds[:]

            for k, v in ds.attrs.items():
                if k == "coordinates":
                    continue

                try:
                    var.setncattr(k, v)

                except Exception:
                    pass

    with xr.open_dataset(f"{nc_path}", engine = "netcdf4") as nc_dst:
        nc_out = nc_dst.load()

    # nc_regridded = nc_regridded.where(nc_regridded != 0)

    time_val = np.datetime64(date.strftime("%Y-%m-%dT00:00:00"))
    nc_out = nc_out.expand_dims(
        time = [pd.Timestamp(time_val)]
    )

    nc_out['lat'].attrs = {
        "units": "degrees_north",
        "long_name": "latitude coordinates",
        "standard_name": "latitude",
    }
    nc_out['lon'].attrs = {
        "units": "degrees_east",
        "long_name": "longitudal coordinates",
        "standard_name": "longitude",
    }

    for var in set(RENAME_TABLE.values()):
        if var in nc_out:
            nc_out[var].attrs = {
                "units": "K",
                "long_name": nc_out[var].attrs.get("long_name", "Brightness Temperature"),
                "standard_name": "brightness_temperature",
                "grid_mapping": "crs",
                "coordinates": "time lon lat",
            }

    nc_out["crs"] = xr.DataArray(
        data = 0,
        attrs={
            "grid_mapping_name": "polar_stereographic",
            "straight_vertical_longitude_from_pole": -45.0,
            "latitude_of_projection_origin": 90.0,
            "standard_parallel": 70.0,
            "false_easting": 0.0,
            "false_northing": 0.0,
            "semi_major_axis": 6378273.0,
            "inverse_flattening": 298.279411123064,
            "proj4_string": "+proj=stere +lat_0=90 +lat_ts=70 +lon_0=-45 +datum=hughes +units=m +no_defs",
        },
    )

    nc_out.attrs = {
            "Conventions": "CF-1.6",
            "title": nc_out.attrs.get("title", ""),
            "institution": nc_out.attrs.get("institution", ""),
            "references": nc_out.attrs.get("references", ""),
            "instruments": nc_out.attrs.get("instruments", ""),
            "time_coverage_start": date.strftime("%Y-%m-%dT00:00:00Z"),
            "time_coverage_end": date.strftime("%Y-%m-%dT23:59:59Z"),
            "geospatial_lat_min": float(nc_out["lat"].min()),
            "geospatial_lat_max": 90.0,
            "geospatial_lon_min": -180.0,
            "geospatial_lon_max": 180.0
    }

    nc_out.to_netcdf(nc_path)
    print(f"written: {nc_path}")

def main():
    # OUTDIR = pathlib.Path(f"{NSIDC_ROOT}/Data/tmp")
    OUTDIR = pathlib.Path(f"{NOWWIND_NSIDC_ROOT}/Data/tmp")

    os.makedirs(OUTDIR, exist_ok=True)

    PRODUCTS = {
        "AU_SI12": {
            "DATES": ("2002-06-01", "2025-08-31"),
            # "DATES": ("2020-01-01", "2020-01-01"),
            # "DATES": ("2002-06-01", "2002-06-01"),
            # "DATES": ("2024-03-28", "2024-03-28"),
        },

        # "AU_SI25": {
        #     "DATES": ("2020-01-30", "2020-01-30"),
        #     "GRANULE_NAME": "*.he5"
        # }
    }

    ensure_login()
    all_results = []
    for short_name, cfg in PRODUCTS.items():
        print(f"\n=== {short_name} ===")
        results = earthaccess.search_data(
            short_name = short_name,
            temporal = cfg['DATES'],
        )
        # print(results)
        print(f"   {short_name} -> {len(results)} match(es)")
        all_results.extend(results)

    downloaded = earthaccess.download(all_results, local_path = str(OUTDIR))
    print(f"Downloaded {len(downloaded)} files to {OUTDIR.resolve()}")

    for ph in OUTDIR.glob("*.ph"):
        ph.unlink(missing_ok=True)

    # Prepare regridder
    he5_files = list(OUTDIR.glob("*12km*.he5"))

    first_file = he5_files[0]
    grid_size = str(first_file.stem)[17:19]


    for f in tqdm(list(OUTDIR.glob('*12km*.he5'))):
        yyyymmdd = str(f)[-12:-4]
        product_key = str(f.stem)[6]

        product = 'amsr-aq' if product_key == 'E' else 'amsr2-gw1'

        fpath = f"{OUTDIR.resolve().parent}/{product}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}"

        os.makedirs(fpath, exist_ok=True)

        he5_to_nc(f, f"{fpath}/{f.stem}.nc", grid_size, yyyymmdd)

        # Delete file
        # f.unlink(missing_ok=True)



if __name__ == "__main__":
    main()
