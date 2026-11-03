import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import glob
import netCDF4
import cmocean
import numpy as np
import xesmf as xe
import xarray as xr

from scipy import ndimage
from matplotlib import pyplot as plt
from cartopy import crs as ccrs

from config.paths import PATH_INFERENCE, NSIDC_RAW_DATA, NSIDC_DATA_ROOT
from SIC_Retrievals.nasateam import nasateam_sic

def calculate_TIC(tb89v, tb19v, sic, r_upper = 0.05, r_lower = 0.015):
    r_eps = tb89v / tb19v
    r_prime = r_eps - ndimage.median_filter(r_eps, size = 7)

    r_prime[sic < 90] = np.nan

    TIC = np.zeros_like(r_prime)

    TIC[r_prime > r_upper] = 1
    TIC[r_prime < r_lower] = 0

    mask = (r_prime >= r_lower) & (r_prime <= r_upper)
    TIC[mask] = (r_prime[mask] - r_lower) / (r_upper - r_lower)

    return np.ma.masked_where(np.ma.getmask(sic), TIC)


def make_grid(grid, key):
    with netCDF4.Dataset(grid, "r") as nc_src:
        lat = nc_src.variables[f'lat_{key}'][:]
        lon = nc_src.variables[f'lon_{key}'][:]

    return xr.Dataset({"lat": (["y", "x"], lat), "lon": (["y", "x"], lon)})

def get_regridder(sample):
    WEIGHTS_PATH = pathlib.Path(f"{PROJECT_ROOT}/LeadAnalysis/amsr_ps6km_bilinear_weights.nc")

    src_grid = make_grid(sample, 'lr')
    target_grid = make_grid(sample, 'hr')

    if WEIGHTS_PATH.exists():
        regridder = xe.Regridder(src_grid, target_grid, "bilinear", weights = str(WEIGHTS_PATH))

    else:
        regridder = xe.Regridder(src_grid, target_grid, "bilinear")
        regridder.to_netcdf(str(WEIGHTS_PATH))

    return regridder

def main():
    weights = sys.argv[1]
    PATH_DATA = f"{PATH_INFERENCE}/predictions/19-23-37-89/{weights}"
    # PATH_DATA = f"{NSIDC_RAW_DATA}/amsr-aq"

    files = sorted(glob.glob(f"{PATH_DATA}/2003/03/13/*.nc"))

    regridder = get_regridder(files[0])

    with netCDF4.Dataset(f"{NSIDC_DATA_ROOT}/NSIDC-0780_SeaIceRegions_PS-N6.25km_v1.0.nc", 'r') as nc_land:
        lsmask = np.where(nc_land.variables["sea_ice_region_surface_mask"][:] >= 30, 1, 0)

    with netCDF4.Dataset(files[0], "r") as nc:
        # amsrsic = regridder(lr.variables['SI_12km_NH_ICECON_DAY'][0, :], keep_attrs = True)
        amsr19v = regridder(nc.variables['amsr_tb19v'][:].filled(np.nan))
        amsr19h = regridder(nc.variables['amsr_tb19h'][:].filled(np.nan))
        amsr23v = regridder(nc.variables['amsr_tb23v'][:].filled(np.nan))
        amsr37v = regridder(nc.variables['amsr_tb37v'][:].filled(np.nan))

        sr19v = regridder(nc.variables['sr_tb19v'][0, :].filled(np.nan))
        sr19h = regridder(nc.variables['sr_tb19h'][0, :].filled(np.nan))
        sr23v = regridder(nc.variables['sr_tb23v'][0, :].filled(np.nan))
        sr37v = regridder(nc.variables['sr_tb37v'][0, :].filled(np.nan))

        ens19v = regridder(nc.variables['ensemble_mean_tb19v'][:].filled(np.nan))
        ens19h = regridder(nc.variables['ensemble_mean_tb19h'][:].filled(np.nan))
        ens23v = regridder(nc.variables['ensemble_mean_tb23v'][:].filled(np.nan))
        ens37v = regridder(nc.variables['ensemble_mean_tb37v'][:].filled(np.nan))

        amsrsic = np.ma.masked_where(lsmask == 1, nasateam_sic(amsr19v, amsr19h, amsr23v, amsr37v, "AMSR"))

        amsr89v = np.ma.masked_where(lsmask == 1, nc.variables['amsr_tb89v'][:])
        lat = nc.variables['lat_hr'][:]
        lon = nc.variables['lon_hr'][:]

        srsic = np.ma.masked_where(lsmask == 1, nasateam_sic(sr19v, sr19h, sr23v, sr37v, "AMSR"))

        sr89v = np.ma.masked_where(lsmask == 1, nc.variables['sr_tb89v'][0, :])

        enssic = np.ma.masked_where(lsmask == 1, nasateam_sic(ens19v, ens19h, ens23v, ens37v, "AMSR"))

        ens89v = np.ma.masked_where(lsmask == 1, nc.variables['ensemble_mean_tb89v'][:])


    map_proj = ccrs.NorthPolarStereo(central_longitude=-45)
    data_proj = ccrs.PlateCarree()

    # with netCDF4.Dataset(file, "r") as nc:
        # lat = nc['lat'][:]
        # lon = nc['lon'][:]

        # srsic = nc['sr_sic'][0, :]
        # sr89v = np.ma.masked_where(np.ma.getmask(srsic), nc['sr_tb89v'][0, :])
        # sr19v = np.ma.masked_where(np.ma.getmask(srsic), nc['sr_tb19v'][0, :])

        # amsrsic = nc['amsr_sic'][:]
        # amsr89v = np.ma.masked_where(np.ma.getmask(amsrsic), nc['amsr_tb89v'][:])
        # amsr19v = np.ma.masked_where(np.ma.getmask(amsrsic), nc['amsr_tb19v'][:])

    # TIC_sr = calculate_TIC(sr89v, sr19v, srsic)

    # Commented out suggested r_upper from Ivanova2016
    TIC_amsr = calculate_TIC(amsr89v, amsr19v, amsrsic) #, r_upper=.113)
    TIC_sr = calculate_TIC(sr89v, sr19v, srsic)# , r_upper=.113)
    TIC_ens = calculate_TIC(ens89v, ens19v, enssic)# , r_upper=.113)

    fig, ax = plt.subplots(ncols = 3, nrows=3, subplot_kw= {'projection': map_proj}, figsize = (30, 30))

    ax[0,0].set_extent([-180, 180, 70, 90], crs = data_proj)
    ax[0,1].set_extent([-180, 180, 70, 90], crs = data_proj)
    ax[0,2].set_extent([-180, 180, 70, 90], crs = data_proj)
    ax[1,0].set_extent([-180, 180, 70, 90], crs = data_proj)
    ax[1,1].set_extent([-180, 180, 70, 90], crs = data_proj)
    ax[1,2].set_extent([-180, 180, 70, 90], crs = data_proj)
    ax[2,0].set_extent([-180, 180, 70, 90], crs = data_proj)
    ax[2,1].set_extent([-180, 180, 70, 90], crs = data_proj)
    ax[2,2].set_extent([-180, 180, 70, 90], crs = data_proj)

    ice_cm = cmocean.cm.ice.copy()
    ice_cm.set_bad(color = 'beige')

    amsrvmin, amsrvmax = np.min(amsr89v.data), np.max(amsr89v.data)

    ax[0,0].pcolormesh(lon, lat, amsr89v.data, transform = data_proj, cmap = 'cubehelix', vmin = amsrvmin, vmax = amsrvmax)
    ax[0,0].set_title('AMSR 89V GHz')

    ax[0,1].pcolormesh(lon, lat, amsrsic, transform = data_proj, cmap = ice_cm)
    ax[0,1].set_title('nasateam sic')

    ax[0,2].pcolormesh(lon, lat, TIC_amsr, transform = data_proj, cmap = 'hot')
    ax[0,1].set_title('AMSRE target')

    ax[1,0].pcolormesh(lon, lat, sr89v.data, transform = data_proj, cmap = 'cubehelix', vmin = amsrvmin, vmax = amsrvmax)
    ax[1,0].set_title('Diffusion 89V GHz')

    ax[1,1].pcolormesh(lon, lat, srsic, transform = data_proj, cmap = ice_cm)
    ax[1,1].set_title('Diffusion NasaTeam SIC')

    ax[1,2].pcolormesh(lon, lat, TIC_sr, transform = data_proj, cmap = 'hot')
    ax[1,2].set_title('Diffusion')

    ax[2,0].pcolormesh(lon, lat, ens89v.data, transform = data_proj, cmap = 'cubehelix', vmin = amsrvmin, vmax = amsrvmax)
    ax[2,0].set_title('Ens.mean 89V GHz')

    ax[2,1].pcolormesh(lon, lat, enssic, transform = data_proj, cmap = ice_cm)
    ax[2,1].set_title('Ens.mean NasaTeam SIC')

    ax[2,2].pcolormesh(lon, lat, TIC_ens, transform = data_proj, cmap = 'hot')
    ax[2,2].set_title('Ens.mean')

    fig.savefig("test_TIC.png", bbox_inches = 'tight')





if __name__ == "__main__":
    main()