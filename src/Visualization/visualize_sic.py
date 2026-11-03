import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path().resolve().parent)
sys.path.insert(0, PROJECT_ROOT)

import netCDF4
import cmocean
import seaborn as sns
import numpy as np
import scipy as sp

from matplotlib import pyplot as plt, path as mpath
from cartopy import crs as ccrs, feature as cfeature

from config.paths import NOWWIND_INFERENCE, NSIDC_HR_DATA_ROOT, NOWWIND_NSIDC_ROOT
from SIC_Retrievals.nasateam import nasateam_sic


def plot_sic(ax, lon, lat, sic, cmap, vmin = 0, vmax = 100):
    data_proj = ccrs.PlateCarree()

    ax.set_extent([-180, 180, 65, 90], crs = data_proj)

    # Make the plot map boundary circular
    theta = np.linspace(0, 2 * np.pi, 100)
    center, radius = [0.5, 0.5], 0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)

    ax.coastlines(linewidth = 0.6, color = "white", zorder = 4)
    mesh = ax.pcolormesh(lon, lat, sic, vmin = vmin, vmax = vmax, transform = data_proj, zorder = 1, cmap = cmap)
    ax.add_feature(cfeature.LAND, facecolor = "#3a3a3a", zorder = 2)

    ax.gridlines(color = "white", alpha = 0.3, linewidth = 0.5)

    for lon in range(-180, 180, 60):
        lat = 63.5
        lon_label = lon

        suffix = ''
        if lon > 0:
            suffix = 'E'

        elif lon == -180:
            suffix = ''

        elif lon < 0:
            suffix = 'W'

        # Manual tick adjustments
        # 120 might overlap with title
        if lon == 120:
            lat = 63
            lon = 110

        # -120 tick label enters figure
        if lon == -120:
            lat = 61.5

        # Same as above
        if lon == 60:
            lat = 62

        ax.text(lon, lat, f'{np.abs(lon_label)}°{suffix}', transform = data_proj, ha = 'center', va = 'center', fontsize = 12, zorder = 5)

    return ax, mesh

def plot_sic_subregion(ax, lon, lat, sic, cmap, vmin = 0, vmax = 100):
    data_proj = ccrs.PlateCarree()

    ax.set_extent([0, 64, 70, 85], crs = data_proj)

    ax.coastlines(linewidth = 0.6, color = "white", zorder = 4)
    mesh = ax.pcolormesh(lon, lat, sic, vmin = vmin, vmax = vmax, transform = data_proj, zorder = 1, cmap = cmap)
    ax.add_feature(cfeature.LAND, facecolor = "#3a3a3a", zorder = 2)

    ax.gridlines(color = "white",
                 alpha = 0.3,
                 linewidth = 0.5,
                 draw_labels = {"bottom": "x", "right": "x", "left": "y"},
                 y_inline = False,
                 xlabel_style = {"rotation": 45},
                 ylabel_style = {"rotation": 0})

    return ax, mesh

def plot_pdf(ax, ssmi, amsr, sr, ens):
    sns.kdeplot(ssmi.ravel(), ax = ax, label = "SSM/IS")
    sns.kdeplot(amsr.ravel(), ax = ax, label = "AMSR")
    sns.kdeplot(sr.ravel(), ax = ax, label = "Diffusion")
    sns.kdeplot(ens.ravel(), ax = ax, label = "Deterministic")

    # compute wasserstein distance
    line_ssmi = ax.lines[0]

    line_amsr = ax.lines[1]

    line_sr = ax.lines[2]

    line_det = ax.lines[3]

    xssmi, yssmi = line_ssmi.get_data()
    xamsr, yamsr = line_amsr.get_data()
    xsr, ysr = line_sr.get_data()
    xdet, ydet = line_det.get_data()

    wasserstein_ssmi_amsr = sp.stats.wasserstein_distance(xssmi, xamsr, u_weights = yssmi, v_weights = yamsr)
    print(f"{wasserstein_ssmi_amsr=}")
    wasserstein_ssmi_sr = sp.stats.wasserstein_distance(xssmi, xsr, u_weights = yssmi, v_weights = ysr)
    print(f"{wasserstein_ssmi_sr=}")
    wasserstein_ssmi_det = sp.stats.wasserstein_distance(xssmi, xdet, u_weights = yssmi, v_weights = ydet)
    print(f"{wasserstein_ssmi_det=}")

    wasserstein_amsr_sr = sp.stats.wasserstein_distance(xamsr, xsr, u_weights = yamsr, v_weights = ysr)
    print(f"{wasserstein_amsr_sr=}")
    wasserstein_amsr_det = sp.stats.wasserstein_distance(xamsr, xdet, u_weights = yamsr, v_weights = ydet)
    print(f"{wasserstein_amsr_det=}")
    wasserstein_amsr_ssmi = sp.stats.wasserstein_distance(xamsr, xssmi, u_weights = yamsr, v_weights = yssmi)
    print(f"{wasserstein_amsr_ssmi=}")

    ax.grid(True)

    return ax

def sic_example(fig, ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8, base_font = 16):
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]
    yyyymmdd = "20240328"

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
        sr19v = nc.variables['sr_tb19v'][:]
        sr19h = nc.variables['sr_tb19h'][:]
        sr23v = nc.variables['sr_tb23v'][:]
        sr37v = nc.variables['sr_tb37v'][:]

        lat_lr = nc.variables['lat_lr'][:]
        lon_lr = nc.variables['lon_lr'][:]

    sr_sic = np.zeros_like(sr37v)

    for i in range(sr37v.shape[0]):
        sr_sic[i] = nasateam_sic(sr19v[i], sr19h[i], sr23v[i], sr37v[i], "AMSR")
        sr_sic[i] = np.ma.masked_where(sic_conditions(sr_sic[i]), sr_sic[i])


    with netCDF4.Dataset(f"{PROJECT_ROOT}/NSIDC/Data/amsr2-gw1/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/AMSR_U2_L3_SeaIce12km_B04_{yyyymmdd}.nc", "r") as nc:
        amsr19v = nc.variables['tb19v'][0]
        amsr19h = nc.variables['tb19h'][0]
        amsr23v = nc.variables['tb23v'][0]
        amsr37v = nc.variables['tb37v'][0]

    amsr_sic = nasateam_sic(amsr19v, amsr19h, amsr23v, amsr37v, "AMSR")
    amsr_sic = np.ma.masked_where(sic_conditions(amsr_sic), amsr_sic)

    with netCDF4.Dataset(f"{NOWWIND_NSIDC_ROOT}/Data/ssmis-f18/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_F18_25km_{yyyymmdd}_v6.0.nc", "r") as nc:
        ssmi19v = nc.variables['tb19v'][0]
        ssmi19h = nc.variables['tb19h'][0]
        ssmi23v = nc.variables['tb22v'][0]
        ssmi37v = nc.variables['tb37v'][0]

    ssmi_sic = nasateam_sic(ssmi19v, ssmi19h, ssmi23v, ssmi37v, "F18")
    ssmi_sic = np.ma.masked_where(sic_conditions(ssmi_sic), ssmi_sic)

    cmap = cmocean.cm.ice.copy()
    cmap.set_bad("#0b1a2b")

    std_cmap = plt.colormaps["inferno"].copy()
    std_cmap.set_bad("#0b1a2b")

    ax1, mesh1 = plot_sic(ax1, lon_lr, lat_lr, ssmi_sic, cmap)
    ax2, mesh2 = plot_sic(ax2, lon_lr, lat_lr, amsr_sic, cmap)
    ax3, mesh3 = plot_sic(ax3, lon_lr, lat_lr, np.nanmean(sr_sic, axis = 0), cmap)
    ax4, mesh4 = plot_sic(ax4, lon_lr, lat_lr, np.nanstd(sr_sic, axis = 0), std_cmap, vmax = np.nanstd(sr_sic, axis = 0).max())

    ax1.set_title("SSMIS-F18", fontsize = base_font, fontweight = 'bold')
    ax2.set_title("AMSR2", fontsize = base_font, fontweight = 'bold')
    ax3.set_title("Ens. mean", fontsize = base_font, fontweight = 'bold')
    ax4.set_title("Ens. std", fontsize = base_font, fontweight = 'bold')

    ax5, mesh5 = plot_sic_subregion(ax5, lon_lr, lat_lr, ssmi_sic, cmap)
    ax6, mesh6 = plot_sic_subregion(ax6, lon_lr, lat_lr, amsr_sic, cmap)
    ax7, mesh7 = plot_sic_subregion(ax7, lon_lr, lat_lr, np.nanmean(sr_sic, axis = 0), cmap)
    ax8, mesh8 = plot_sic_subregion(ax8, lon_lr, lat_lr, sr_sic[0], cmap)

    ax8.set_title("Diffusion ctrl.", fontsize = base_font, fontweight = 'bold')

    cbar = fig.colorbar(mesh1, ax = [ax1, ax2, ax3], location = "left", orientation = "vertical", fraction = 0.035, pad = 0.008, shrink = 0.9)
    cbar.set_label("Sea Ice Concentration [%]", fontsize = base_font - 2)
    cbar.ax.tick_params(labelsize = base_font - 4)

    cbar = fig.colorbar(mesh4, ax = [ax4], orientation = "vertical", location = "right", fraction = 0.035, pad = 0.008, shrink = 0.9)
    cbar.set_label("Ensemble std. [%]", fontsize = base_font - 2)
    cbar.ax.tick_params(labelsize = base_font - 4)

    return fig, ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8


def old_withdists_sic_example(fig, ax1, ax2, ax3, ax4, ax51, ax52, ax53, ax61, ax62, base_font = 16):
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]
    yyyymmdd = "20240328"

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
    PATH_DET = f"{NOWWIND_INFERENCE}/predictions/19-23-37-89/arch_transformer_deep_HR_Deterministic_19-23-37-89_10091557"

    with netCDF4.Dataset(f"{PATH_DATA}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc", 'r') as nc:
        sr19v = nc.variables['sr_tb19v'][:]
        sr19h = nc.variables['sr_tb19h'][:]
        sr23v = nc.variables['sr_tb23v'][:]
        sr37v = nc.variables['sr_tb37v'][:]

        lat_lr = nc.variables['lat_lr'][:]
        lon_lr = nc.variables['lon_lr'][:]

    sr_sic = np.zeros_like(sr37v)

    for i in range(sr37v.shape[0]):
        sr_sic[i] = nasateam_sic(sr19v[i], sr19h[i], sr23v[i], sr37v[i], "AMSR")
        sr_sic[i] = np.ma.masked_where(sic_conditions(sr_sic[i]), sr_sic[i])


    with netCDF4.Dataset(f"{PROJECT_ROOT}/NSIDC/Data/amsr2-gw1/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/AMSR_U2_L3_SeaIce12km_B04_{yyyymmdd}.nc", "r") as nc:
        amsr19v = nc.variables['tb19v'][0]
        amsr19h = nc.variables['tb19h'][0]
        amsr23v = nc.variables['tb23v'][0]
        amsr37v = nc.variables['tb37v'][0]

    amsr_sic = nasateam_sic(amsr19v, amsr19h, amsr23v, amsr37v, "AMSR")
    amsr_sic = np.ma.masked_where(sic_conditions(amsr_sic), amsr_sic)

    with netCDF4.Dataset(f"{NOWWIND_NSIDC_ROOT}/Data/ssmis-f18/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_F18_25km_{yyyymmdd}_v6.0.nc", "r") as nc:
        ssmi19v = nc.variables['tb19v'][0]
        ssmi19h = nc.variables['tb19h'][0]
        ssmi23v = nc.variables['tb22v'][0]
        ssmi37v = nc.variables['tb37v'][0]

    ssmi_sic = nasateam_sic(ssmi19v, ssmi19h, ssmi23v, ssmi37v, "F18")
    ssmi_sic = np.ma.masked_where(sic_conditions(ssmi_sic), ssmi_sic)

    cmap = cmocean.cm.ice.copy()
    cmap.set_bad("#0b1a2b")

    std_cmap = plt.colormaps["inferno"].copy()
    std_cmap.set_bad("#0b1a2b")

    ax1, mesh1 = plot_sic(ax1, lon_lr, lat_lr, ssmi_sic, cmap)
    ax2, mesh2 = plot_sic(ax2, lon_lr, lat_lr, sr_sic[0], cmap)
    ax3, mesh3 = plot_sic(ax3, lon_lr, lat_lr, amsr_sic, cmap)
    ax4, mesh4 = plot_sic(ax4, lon_lr, lat_lr, np.nanstd(sr_sic, axis = 0), std_cmap, vmax = np.nanstd(sr_sic, axis = 0).max())
    ax51, mesh51 = plot_sic_subregion(ax51, lon_lr, lat_lr, sr_sic[0], cmap)
    ax52, mesh52 = plot_sic_subregion(ax52, lon_lr, lat_lr, np.nanmean(sr_sic, axis = 0), cmap)
    ax53, mesh53 = plot_sic_subregion(ax53, lon_lr, lat_lr, ssmi_sic, cmap)

    with netCDF4.Dataset(f"{PATH_DET}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc", 'r') as nc:
        det19v = nc.variables["sr_tb19v"][:]
        det37v = nc.variables["sr_tb37v"][:]

    ax61 = plot_pdf(ax61, ssmi37v, amsr37v, sr37v[0], det37v)
    ax62 = plot_pdf(ax62, ssmi19v, amsr19v, sr19v[0], det19v)
    ax61.legend()


    ax1.set_title("SSM/IS", fontsize = base_font, fontweight = 'bold')
    ax2.set_title("Diffusion", fontsize = base_font, fontweight = 'bold')
    ax3.set_title("AMSR", fontsize = base_font, fontweight = 'bold')
    ax4.set_title("Ens. std", fontsize = base_font, fontweight = 'bold')
    ax51.set_title("Diffusion ctrl.", fontsize = base_font, fontweight = 'bold')
    ax52.set_title("Ens. mean", fontsize = base_font, fontweight = 'bold')
    # ax53.set_title("Ens. mean", fontsize = base_font, fontweight = 'bold')
    ax61.set_title("Brightness Temp. 37V GHz", fontsize = base_font, fontweight = 'bold')
    ax62.set_title("Brightness Temp. 19V GHz", fontsize = base_font, fontweight = 'bold')

    cbar = fig.colorbar(mesh3, ax = [ax1, ax2, ax3], orientation = "vertical", fraction = 0.05, pad = 0.01, shrink = 0.9)
    cbar.set_label("Sea Ice Concentration [%]", fontsize = base_font - 2)
    cbar.ax.tick_params(labelsize = base_font - 4)

    cbar = fig.colorbar(mesh4, ax = [ax4], orientation = "vertical", location = "right", fraction = 0.05, pad = 0.01, shrink = 0.9)
    cbar.set_label("Ensemble std. [%]", fontsize = base_font - 2)
    cbar.ax.tick_params(labelsize = base_font - 4)

    return fig, ax1, ax2, ax3, ax4, ax51, ax52, ax53, ax61, ax62