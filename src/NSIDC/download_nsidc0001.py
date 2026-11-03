import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import os
import netCDF4
import earthaccess
import pyproj
import h5py

import numpy as np
import xarray as xr
import xesmf as xe

from tqdm import tqdm

from config.paths import NSIDC_ROOT, NOWWIND_NSIDC_ROOT
from NSIDC.download_nsidcau_si125_regrid import ensure_login

def split_by_sensor(nc_path, output_dir, regridder, nc12_path = None):
    """
    Split NSIDC0001 NetCDF4 files into seperate files per group (each sensor is its own group in the file).
    Global attributes, dimensions and coordinate variables are preserved.
    One output file is created per group, named after itself.
    """
    DMSP_platforms = {
        'F08': 'ssmi-f8',
        'F11': 'ssmi-f11',
        'F13': 'ssmi-f13',
        'F17': 'ssmis-f17',
        'F18': 'ssmis-f18',
    }

    NSIDC0001_RENAME = {
        "TB_19H": "tb19h",
        "TB_19V": "tb19v",
        "TB_22V": "tb22v",
        "TB_37H": "tb37h",
        "TB_37V": "tb37v",
    }

    NSIDC0001_89_RENAME = {
        "TB_85H": "tb89h", "TB_85V": "tb89v",
        "TB_91H": "tb89h", "TB_91V": "tb89v",
    }

    with netCDF4.Dataset(nc_path, "r") as nc_src:
        for group_name, grp in nc_src.groups.items():
            yyyymmdd = nc_path.stem[-13:-5]
            output_name = f"{nc_path.stem[:17]}_{group_name}_{nc_path.name[17:]}"
            output_path = f"{output_dir}/{DMSP_platforms[group_name]}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}"

            os.makedirs(output_path, exist_ok=True)

            with netCDF4.Dataset(f"{output_path}/{output_name}", "w", format = "NETCDF4") as nc_dst:
                # Copy global attrs
                nc_dst.setncatts(
                    {
                        a: " ; ".join(p.strip() for p in nc_src.getncattr(a).split(";") if group_name in p) if a == "platform" else nc_src.getncattr(a) for a in nc_src.ncattrs()
                    }
                )

                # Copy dimensions
                for dim_name, dim in nc_src.dimensions.items():
                    nc_dst.createDimension(
                        dim_name,
                        None if dim.isunlimited() else len(dim)
                    )

                # Copy coordinates
                for var_name, var in nc_src.variables.items():
                    out_var = nc_dst.createVariable(
                        var_name,
                        var.datatype,
                        var.dimensions,
                    )
                    out_var.setncatts(
                        {a: var.getncattr(a) for a in var.ncattrs() if a != "_FillValue"}
                    )
                    out_var[:] = var[:]

                # Reconstruct lat/lon
                x = nc_dst.variables['x'][:]
                y = nc_dst.variables['y'][:]

                xx, yy = np.meshgrid(x, y)

                transformer = pyproj.Transformer.from_crs(
                    nc_dst.getncattr('geospatial_bounds_crs'),
                    "EPSG:4326",
                    always_xy=True
                )

                lon, lat = transformer.transform(xx, yy)
                nc_dst.createVariable(
                    'lat',
                    'f4',
                    ('y', 'x'),
                )
                nc_dst['lat'][:] = lat

                nc_dst.createVariable(
                    'lon',
                    'f4',
                    ('y', 'x'),
                )
                nc_dst['lon'][:] = lon


                # Copy variables
                for var_name, var in grp.variables.items():
                    # if "22" in var_name:
                    #     continue

                    fill = var._FillValue if hasattr(var, "_FillValue") else None
                    out_var = nc_dst.createVariable(
                        var_name,
                        var.datatype,
                        var.dimensions,
                        fill_value=fill,
                    )
                    out_var.setncatts(
                        {a: var.getncattr(a) for a in var.ncattrs() if a != "_FillValue"}
                    )
                    out_var[:] = var[:]


            with xr.open_dataset(f"{output_path}/{output_name}", engine = 'netcdf4') as nc_dst:
                nc_regridded = regridder(nc_dst, keep_attrs = True)

            nc_regridded = nc_regridded.where(nc_regridded != 0)
            for var in nc_regridded.data_vars:
                for attr in ('valid_range', 'scale_factor', 'add_offset'):
                    nc_regridded[var].attrs.pop(attr, None)

            rename_map = {}
            for old_name in list(nc_regridded.data_vars):
                key = "_".join([old_name.split("_")[0]] + old_name.split("_")[2:])
                if key in NSIDC0001_RENAME:
                    rename_map[old_name] = NSIDC0001_RENAME[key]
            nc_regridded = nc_regridded.rename(rename_map)

            nc_regridded["lat"].attrs = {
                "units": "degrees_north",
                "long_name": "latitude coordinate",
                "standard_name": "latitude",
            }
            nc_regridded["lon"].attrs = {
                "units": "degrees_east",
                "long_name": "longitude coordinate",
                "standard_name": "longitude",
            }

            for var in nc_regridded.data_vars:
                if var in ("lat", "lon", "crs"):
                    continue

                nc_regridded[var].attrs = {
                "units": "K",
                "long_name": nc_regridded[var].attrs.get("long_name", "Brightness Temperature"),
                "standard_name": "brightness_temperature",
                "grid_mapping": "crs",
                "coordinates": "time lat lon",
            }
                
            nc_regridded["crs"] = xr.DataArray(
                data=0,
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

            nc_regridded.attrs = {
                "Conventions": "CF-1.8",
                "title": "DMSP SSM/I-SSMIS Daily Polar Gridded Brightness Temperatures",
                "institution": nc_regridded.attrs.get("institution", ""),
                "time_coverage_start": f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:]}T00:00:00Z",
                "time_coverage_end": f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:]}T23:59:59Z",
                "instruments": DMSP_platforms[group_name],
                "geospatial_lat_min": float(nc_regridded["lat"].min()),
                "geospatial_lat_max": 90.0,
                "geospatial_lon_min": -180.0,
                "geospatial_lon_max": 180.0,
                "regrid_method": "bilinear",
            }

            if nc12_path is not None:
                with netCDF4.Dataset(nc12_path, "r") as nc12_src:
                    grp12 = nc12_src.groups.get(group_name)
                    if grp12 is not None:
                        tmp_path = f"{output_path}/.tmp_{group_name}.nc"

                        with netCDF4.Dataset(tmp_path, "w", format="NETCDF4") as nc_tmp:
                            for dim_name, dim in nc12_src.dimensions.items():
                                nc_tmp.createDimension(dim_name, None if dim.isunlimited() else len(dim))
                            for var_name, var in nc12_src.variables.items():
                                ov = nc_tmp.createVariable(var_name, var.datatype, var.dimensions)
                                ov.setncatts({a: var.getncattr(a) for a in var.ncattrs() if a != "_FillValue"})
                                ov[:] = var[:]
                            for var_name, var in grp12.variables.items():
                                if not any(ch in var_name for ch in ("85", "91")):
                                    continue
                                fill = var._FillValue if hasattr(var, "_FillValue") else None
                                ov = nc_tmp.createVariable(var_name, var.datatype, var.dimensions, fill_value=fill)
                                ov.setncatts({a: var.getncattr(a) for a in var.ncattrs() if a != "_FillValue"})
                                ov[:] = var[:]

                        with xr.open_dataset(tmp_path, engine="netcdf4") as ds12:
                            ds12 = ds12.load()

                        for var in list(ds12.data_vars):
                            ds12[var] = ds12[var].where(ds12[var] != 0)

                        pathlib.Path(tmp_path).unlink(missing_ok=True)

                        rename89 = {}
                        for old_name in list(ds12.data_vars):
                            key = "_".join([old_name.split("_")[0]] + old_name.split("_")[2:])
                            if key in NSIDC0001_89_RENAME:
                                rename89[old_name] = NSIDC0001_89_RENAME[key]
                        ds12 = ds12.rename(rename89)

                        for var in ("tb89h", "tb89v"):
                            if var in ds12:
                                nc_regridded[var] = xr.DataArray(ds12[var].values, dims = list(ds12[var].dims))
                                nc_regridded[var].attrs = {
                                    "units": "K",
                                    "long_name": "89 GHz brightness temperature",
                                    "standard_name": "brightness_temperature",
                                    "grid_mapping": "crs",
                                    "coordinates": "time lat lon",
                                }

            nc_regridded.to_netcdf(f"{output_path}/{output_name}")

            print(f"Written: {output_path}/{output_name}")

def _make_source_grid(nc_path):
    with netCDF4.Dataset(nc_path, "r") as nc_src:
        x = nc_src.variables['x'][:]
        y = nc_src.variables['y'][:]
        crs = nc_src.getncattr('geospatial_bounds_crs')

        xx, yy = np.meshgrid(x, y)
        transformer = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = transformer.transform(xx, yy)
        return xr.Dataset({"lat": (["y", "x"], lat), "lon": (["y", "x"], lon)})

def _make_target_grid_from_amsr(amsr_path):
    with h5py.File(amsr_path, "r") as h5f:
        lat = h5f["/HDFEOS/GRIDS/NpPolarGrid12km/lat"][:]
        lon = h5f["/HDFEOS/GRIDS/NpPolarGrid12km/lon"][:]

    return xr.Dataset({"lat": (["y", "x"], lat), "lon": (["y", "x"], lon)})


def main():
    OUTDIR = pathlib.Path(f"{NOWWIND_NSIDC_ROOT}/Data/tmp")
    WEIGHTS_PATH = pathlib.Path(f"{NSIDC_ROOT}/Data/ssmis_ps12km_bilinear_weights.nc")

    os.makedirs(OUTDIR, exist_ok=True)
    ensure_login()

    PRODUCTS = {
        "25km": {
            "DATES": ("1987-07-09", "2026-01-05"),
            # "DATES": ("2021-06-06", "2021-06-06"),
            # "DATES": ("1992-01-01", "2002-12-31"),
            # "DATES": ("2024-03-28", "2024-03-28"),
            "GRANULE_NAME": "NSIDC0001_TB_PS_N25*"
        },
        "12km": {
            "DATES": ("1987-07-09", "2026-01-05"),
            # "DATES": ("2021-06-06", "2021-06-06"),
            # "DATES": ("1992-01-01", "2002-12-31"),
            # "DATES": ("2024-03-28", "2024-03-28"),
            "GRANULE_NAME": "NSIDC0001_TB_PS_N12*"
        }
    }
    '''
    PRODUCTS = {
        "25km": {
            "DATES": ("1987-07-09", "2026-01-05"),
            "GRANULE_NAME": "NSIDC0001_TB_PS_N25*"
        },
    }
    '''

    all_results = []
    for short_name, cfg in PRODUCTS.items():
        print(f"\n=== {short_name} ===")
        results = earthaccess.search_data(
            short_name = 'NSIDC-0001',
            temporal = cfg['DATES'],
            granule_name = cfg['GRANULE_NAME']
        )
        print(f"    {short_name} -> {len(results)} match(es)")
        all_results.extend(results)

    downloaded = earthaccess.download(all_results, local_path = str(OUTDIR))
    print(f"Downloaded {len(downloaded)} files to {OUTDIR.resolve()}")

    src_grid = _make_source_grid(list(OUTDIR.glob("*N25*.nc"))[0])
    target_grid = _make_target_grid_from_amsr(f"{NSIDC_ROOT}/Data/tmp/AMSR_UE_L3_SeaIce12km_B04_20020601.he5")

    # Prepare regridding object
    if WEIGHTS_PATH.exists():
        regridder = xe.Regridder(src_grid, target_grid, "bilinear", weights = str(WEIGHTS_PATH))
    else:
        regridder = xe.Regridder(src_grid, target_grid, "bilinear")
        regridder.to_netcdf(str(WEIGHTS_PATH))

    n25_files = {f.stem[-13:-5]: f for f in OUTDIR.glob("*N25*.nc")}
    n12_files = {f.stem[-13:-5]: f for f in OUTDIR.glob("*N12*.nc")}

    fpath = str(OUTDIR.resolve().parent)
    for yyyymmdd, f in tqdm(n25_files.items()):
        nc12_path = n12_files.get(yyyymmdd)
        split_by_sensor(f, fpath, regridder, nc12_path = nc12_path)

        f.unlink(missing_ok=True)
        if nc12_path:
            nc12_path.unlink(missing_ok=True)



if __name__ == "__main__":
    main()
