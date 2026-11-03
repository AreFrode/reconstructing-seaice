# Attemt to plot NSIDC Data on a pretty "globe"

import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path().resolve().parent)
sys.path.insert(0, PROJECT_ROOT)

import netCDF4
import cmocean
import numpy as np

from matplotlib import pyplot as plt, path as mpath
from cartopy import crs as ccrs, feature as cfeature

from config.paths import NOWWIND_INFERENCE, NSIDC_HR_DATA_ROOT, NOWWIND_NSIDC_ROOT
from SIC_Retrievals.nasateam import nasateam_sic

def plot_field_reconstuction(ax, lon, lat, field, vmin, vmax, cmap = "cubehelix"):
    data_proj = ccrs.PlateCarree()

    ax.set_extent([-180, 180, 65, 90], crs = data_proj)

    # Make the boundary circular
    theta = np.linspace(0, 2 * np.pi, 100)
    center, radius = [0.5, 0.5], 0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)

    ax.coastlines(linewidth = 0.6, color = "white", zorder = 4)

    ax.pcolormesh(lon, lat, field, vmin = vmin, vmax = vmax, transform = data_proj, cmap = cmap, zorder = 2)
    ax.add_feature(cfeature.OCEAN, facecolor = "#0b1a2b", zorder = 0)
    ax.add_feature(cfeature.LAND, facecolor = "#3a3a3a", zorder = 1)

    if not isinstance(cmap, str):
        ax.add_feature(cfeature.LAND, facecolor = "#3a3a3a", zorder = 3)


    ax.gridlines(color = "white", alpha = 0.3, linewidth = 0.5)

    return ax

def reconstruction_concept(fig, ax1, ax2, ax3, base_font = 16):
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]
    yyyymmdd = "20030319"

    with netCDF4.Dataset(f"{NSIDC_HR_DATA_ROOT}/NSIDC-0780_SeaIceRegions_PS-N12.5km_v1.0.nc", 'r') as nc_land:
        lsmask = np.where(nc_land.variables["sea_ice_region_surface_mask"][:] >= 30, 1, 0)
        seaiceregion = np.where((nc_land.variables['sea_ice_region'][:] >= 1) & (nc_land.variables['sea_ice_region'][:] <= 12), nc_land.variables['sea_ice_region'][:], 0)

    def sic_conditions(sic, criterion = 1):
        return (
            (seaiceregion == 0)
            | (lsmask == 1)
            | (sic < criterion)
        )

    PATH_DATA = f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}"

    with netCDF4.Dataset(f"{PATH_DATA}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc", 'r') as nc:
        sr19v = nc.variables['sr_tb19v'][0]
        sr19h = nc.variables['sr_tb19h'][0]
        sr23v = nc.variables['sr_tb23v'][0]
        sr37v = nc.variables['sr_tb37v'][0]

        lat_lr = nc.variables['lat_lr'][:]
        lon_lr = nc.variables['lon_lr'][:]


    sr_sic = nasateam_sic(sr19v, sr19h, sr23v, sr37v, "AMSR")
    sr_sic = np.ma.masked_where(sic_conditions(sr_sic), sr_sic)

    with netCDF4.Dataset(f"{PROJECT_ROOT}/NSIDC/Data/amsr-aq/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/AMSR_UE_L3_SeaIce12km_B04_{yyyymmdd}.nc", "r") as nc:
        amsr37v = nc.variables['tb37v'][0]

    with netCDF4.Dataset(f"{NOWWIND_NSIDC_ROOT}/Data/ssmi-f13/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_F13_25km_{yyyymmdd}_v6.0.nc", "r") as nc:
        ssmi37v = nc.variables['tb37v'][0]

    vmin = amsr37v.min()
    vmax = amsr37v.max()

    ax1 = plot_field_reconstuction(ax1, lon_lr, lat_lr, ssmi37v, vmin, vmax)
    ax2 = plot_field_reconstuction(ax2, lon_lr, lat_lr, sr37v, vmin, vmax)


    cmap = cmocean.cm.ice.copy()
    cmap.set_bad("#0b1a2b")
    ax3 = plot_field_reconstuction(ax3, lon_lr, lat_lr, sr_sic, 0, 100, cmap)

    ax1.set_title("SSMIS (input)", fontsize = base_font, fontweight = "bold")
    ax2.set_title("Diffusion reconstruction", fontsize = base_font, fontweight = "bold")
    ax3.set_title("Enhanced SIC", fontsize = base_font, fontweight = "bold")

    return fig, ax1, ax2, ax3

def plot_field(lon, lat, field, vmin, vmax, identifier):
    map_proj = ccrs.Orthographic(central_longitude=-45, central_latitude=90)
    data_proj = ccrs.PlateCarree()

    fig, ax = plt.subplots(1, 1, subplot_kw={"projection": map_proj}, figsize = (20, 20))
    ax.set_global()

    ax.add_feature(cfeature.OCEAN, facecolor = "#0b1a2b", zorder = 0)
    ax.add_feature(cfeature.LAND, facecolor = "#3a3a3a", zorder = 1)
    ax.coastlines(linewidth = 0.6, color = "white", zorder = 3)

    ax.pcolormesh(lon, lat, field, vmin = vmin, vmax = vmax, transform = data_proj, cmap = cmocean.cm.thermal, zorder = 2)

    ax.gridlines(color = "white", alpha = 0.3, linewidth = 0.5)

    fig.savefig(f"{PROJECT_ROOT}/Visualization/figures/nsidc_{identifier}_on_globe.png", bbox_inches='tight')


def plot_fields(lons, lats, fields, vmin, vmax):
    with plt.rc_context({'font.size': 16, 'axes.titlesize': 18}):
        map_proj = ccrs.Orthographic(central_longitude=-45, central_latitude=90)
        data_proj = ccrs.PlateCarree()

        dx = 6.25
        ny, nx = fields[0].shape
        width_km = nx * dx
        height_km = ny * dx
        aspect = height_km / width_km

        base_width = 10
        fig, ax = plt.subplots(1, 3, subplot_kw={'projection': map_proj}, constrained_layout = True)

        for i, lon, lat, field in (zip(range(3), lons, lats, fields)):
            ax[i].set_global()

            ax[i].add_feature(cfeature.OCEAN, facecolor = "#0b1a2b", zorder = 0)
            ax[i].add_feature(cfeature.LAND, facecolor = "#3a3a3a", zorder = 1)
            ax[i].coastlines(linewidth = 0.6, color = "white", zorder = 3)

            ax[i].pcolormesh(lon, lat, field, vmin = vmin, vmax = vmax, transform = data_proj, cmap = cmocean.cm.thermal, zorder = 2)
            ax[i].set_aspect('equal')
            ax[i].gridlines(color = "white", alpha = 0.3, linewidth = 0.5)

        ax[0].set_title('Input SSMI')
        ax[1].set_title("Predicted")
        ax[2].set_title("Target AMSR")

        fig.set_size_inches(base_width * 3, base_width * aspect)

        fig.savefig(f"{PROJECT_ROOT}/Visualization/figures/nsidc_comparisson_on_globe.png", bbox_inches = 'tight', dpi = 300)


def main():
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]
    yyyymmdd = "20030319"
    
    PATH_DATA = f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}"

    with netCDF4.Dataset(f"{PATH_DATA}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc", 'r') as nc:
        sr89v = nc.variables['sr_tb89v'][0]

        lat = nc.variables['lat_hr'][:]
        lon = nc.variables['lon_hr'][:]

        lat_lr = nc.variables['lat_lr'][:]
        lon_lr = nc.variables['lon_lr'][:]


    with netCDF4.Dataset(f"{PROJECT_ROOT}/NSIDC/Data/amsr-aq/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/AMSR_UE_L3_SeaIce6km_B04_{yyyymmdd}.nc", "r") as nc:
        amsr89v = nc.variables['tb89v'][0]

    with netCDF4.Dataset(f"{NOWWIND_NSIDC_ROOT}/Data/ssmi-f13/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_F13_25km_{yyyymmdd}_v6.0.nc", "r") as nc:
        ssmi89v = nc.variables['tb89v'][0]

    vmin = amsr89v.min()
    vmax = amsr89v.max()

    # First, I plot all figures individuall
    plot_field(lon_lr, lat_lr, ssmi89v, vmin, vmax, 'ssmi89v')
    plot_field(lon, lat, amsr89v, vmin, vmax, 'amsr89v')
    plot_field(lon, lat, sr89v, vmin, vmax, 'sr89v')

    # Second, plot all on one figuree
    plot_fields([lon_lr, lon, lon], [lat_lr, lat, lat], [ssmi89v, sr89v, amsr89v], vmin, vmax)
     

if __name__ == "__main__":
    main()