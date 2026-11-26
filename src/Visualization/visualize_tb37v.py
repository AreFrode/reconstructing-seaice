import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path().resolve().parent)
sys.path.insert(0, PROJECT_ROOT)

import netCDF4
import numpy as np
import seaborn as sns
import scipy as sp

from matplotlib import pyplot as plt, path as mpath
from cartopy import crs as ccrs, feature as cfeature

from config.paths import NOWWIND_INFERENCE, NOWWIND_NSIDC_ROOT


def plot_pdf(ax, ssmi, amsr, sr, det, channel, base_font):
    sns.kdeplot(ssmi.ravel(), ax = ax, label = "SSMIS", color="#56B4E9")
    sns.kdeplot(amsr.ravel(), ax = ax, label = "AMSR2", color="#E69F00")
    sns.kdeplot(sr.ravel(), ax = ax, label = "Diffusion", color="#CC79A7")
    sns.kdeplot(det.ravel(), ax = ax, label = "Deterministic", color="#D55E00")

    line_ssmi = ax.lines[0]

    line_amsr = ax.lines[1]

    line_sr = ax.lines[2]

    line_det = ax.lines[3]

    ax.set_ylabel(f"Density {channel}", fontsize = base_font - 2)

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

def plot_tb37v(ax, lon, lat, var, vmin, vmax):
    data_proj = ccrs.PlateCarree()

    ax.set_extent([-180, 180, 65, 90], crs = data_proj)

    # Make the boundary circular
    theta = np.linspace(0, 2 * np.pi, 100)
    center, radius = [0.5, 0.5], 0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)

    mesh = ax.pcolormesh(lon, lat, var, vmin = vmin, vmax = vmax, transform = data_proj, cmap = "cubehelix")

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


def tb37v_example(fig, ax1, ax2, ax3, ax4, base_font = 16):
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]
    yyyymmdd = "20240328"

    PATH_DATA = f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}"
    PATH_DET = f"{NOWWIND_INFERENCE}/predictions/19-23-37-89/arch_transformer_deep_HR_Deterministic_19-23-37-89_10091557"

    with netCDF4.Dataset(f"{NOWWIND_NSIDC_ROOT}/Data/ssmis-f18/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_F18_25km_{yyyymmdd}_v6.0.nc", "r") as nc:
        ssmi37v = nc.variables['tb37v'][0]

    with netCDF4.Dataset(f"{PATH_DATA}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc", 'r') as nc:
        diff37v = nc.variables['sr_tb37v'][0]

        lat_lr = nc.variables['lat_lr'][:]
        lon_lr = nc.variables['lon_lr'][:]

 
    with netCDF4.Dataset(f"{PATH_DET}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc", 'r') as nc:
        det37v = nc.variables['sr_tb37v'][:]
 
    with netCDF4.Dataset(f"{NOWWIND_NSIDC_ROOT}/Data/amsr2-gw1/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/AMSR_U2_L3_SeaIce12km_B04_{yyyymmdd}.nc", "r") as nc:
        amsr37v = nc.variables['tb37v'][0]

    vmin = np.ma.min([ssmi37v, diff37v, det37v, amsr37v])
    vmax = np.ma.max([ssmi37v, diff37v, det37v, amsr37v])

    ax1, mesh1 = plot_tb37v(ax1, lon_lr, lat_lr, ssmi37v, vmin, vmax)
    ax2, mesh2 = plot_tb37v(ax2, lon_lr, lat_lr, diff37v, vmin, vmax)
    ax3, mesh3 = plot_tb37v(ax3, lon_lr, lat_lr, det37v, vmin, vmax)
    ax4, mesh4 = plot_tb37v(ax4, lon_lr, lat_lr, amsr37v, vmin, vmax)

    ax1.set_title("SSMIS", fontsize = base_font, fontweight = "bold")
    ax2.set_title("Diffusion", fontsize = base_font, fontweight = "bold")
    ax3.set_title("Deterministic", fontsize = base_font, fontweight = "bold")
    ax4.set_title("AMSR2", fontsize = base_font, fontweight = "bold")

    cbar = fig.colorbar(mesh1, ax = [ax1, ax2, ax3, ax4], location = "left", orientation = "vertical", fraction = 0.05, pad = 0.01, shrink = 0.9)

    return fig, ax1, ax2, ax3, ax4


def tb_dists(fig, ax1, ax2, ax3, base_font):
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]
    yyyymmdd = "20240328"

    PATH_DATA = f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}"
    PATH_DET = f"{NOWWIND_INFERENCE}/predictions/19-23-37-89/arch_transformer_deep_HR_Deterministic_19-23-37-89_10091557"

    with netCDF4.Dataset(f"{NOWWIND_NSIDC_ROOT}/Data/ssmis-f18/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_F18_25km_{yyyymmdd}_v6.0.nc", "r") as nc:
        ssmi19v = nc.variables['tb19v'][0]
        ssmi37v = nc.variables['tb37v'][0]

    with netCDF4.Dataset(f"{NOWWIND_NSIDC_ROOT}/Data/ssmis-f18/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_F18_12.5km_{yyyymmdd}_v6.0.nc", "r") as nc:
        ssmi89v = nc.variables['tb89v'][0]

    with netCDF4.Dataset(f"{PATH_DATA}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc", 'r') as nc:
        # diff19v = np.nanmean(nc.variables['sr_tb19v'][:], axis = 0)
        # diff37v = np.nanmean(nc.variables['sr_tb37v'][:], axis = 0)
        # diff89v = np.nanmean(nc.variables['sr_tb89v'][:], axis = 0)

        diff19v = nc.variables['sr_tb19v'][0]
        diff37v = nc.variables['sr_tb37v'][0]
        diff89v = nc.variables['sr_tb89v'][0]

    with netCDF4.Dataset(f"{PATH_DET}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc", 'r') as nc:
        det19v = nc.variables['sr_tb19v'][:]
        det37v = nc.variables['sr_tb37v'][:]
        det89v = nc.variables['sr_tb89v'][:]
 
    with netCDF4.Dataset(f"{NOWWIND_NSIDC_ROOT}/Data/amsr2-gw1/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/AMSR_U2_L3_SeaIce12km_B04_{yyyymmdd}.nc", "r") as nc:
        amsr19v = nc.variables['tb19v'][0]
        amsr37v = nc.variables['tb37v'][0]

    with netCDF4.Dataset(f"{NOWWIND_NSIDC_ROOT}/Data/amsr2-gw1/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/AMSR_U2_L3_SeaIce6km_B04_{yyyymmdd}.nc", "r") as nc:
        amsr89v = nc.variables['tb89v'][0]


    print("Plot 19V")
    ax1 = plot_pdf(ax1, ssmi19v, amsr19v, diff19v, det19v, "19V", base_font)
    ax1.set_title("Radiance distribution", fontsize = base_font, fontweight = "bold")

    print("Plot 37V")
    ax2 = plot_pdf(ax2, ssmi37v, amsr37v, diff37v, det37v, "37V", base_font)

    print("Plot 89V")
    ax3 = plot_pdf(ax3, ssmi89v, amsr89v, diff89v, det89v, "89V", base_font)

    # ax1.set_title("Brightness Temp. 19V GHz", fontsize = base_font, fontweight = "bold")
    # ax2.set_title("Brightness Temp. 37V GHz", fontsize = base_font, fontweight = "bold")
    # ax3.set_title("Brightness Temp. 89V GHz", fontsize = base_font, fontweight = "bold")

    ax3.set_xlabel("Brightness temperature [K]", fontsize = base_font - 2)
    # ax3.legend(loc = "best", fontsize = base_font - 3, framealpha = 0.9)

    return fig, ax1, ax2, ax3