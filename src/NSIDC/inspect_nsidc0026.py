import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import os
import glob
import netCDF4
import cmocean
import numpy as np
from matplotlib import pyplot as plt, patches as mpatches, colors as mcolors
from cartopy import crs as ccrs, feature as cfeature
from cartopy.mpl.gridliner import LATITUDE_FORMATTER
from scipy import ndimage

from config.paths import NSIDC_ROOT, NOWWIND_INFERENCE, NSIDC_HR_DATA_ROOT, NOWWIND_ROOT
from SIC_Retrievals.nasateam import nasateam_sic
from LeadAnalysis.DetectLeads import calculate_TIC, get_regridder
from LeadAnalysis.LeadGeometry import post_process_tic


NCOLS = 2250
NROWS = 2800






def open_channel_image(paths):
    avhrr_channels = np.zeros((len(paths), NROWS, NCOLS), dtype = '>i2')

    for i, path in enumerate(paths):
        with open(path, "rb") as f:
            f.seek(512)

            avhrr_channels[i] = np.fromfile(f, dtype = '>i2').reshape(NROWS, NCOLS)

    return avhrr_channels

def open_calibrated_channel_image(paths):
    # avhrr_channels = np.zeros((len(paths), NROWS, NCOLS), dtype = '>i2')

    with open(paths[3], "rb") as f:
        f.seek(512)

        avhrr_channels = np.fromfile(f, dtype = '>i2').reshape(NROWS, NCOLS)


    return (avhrr_channels - 500.) / 10.



def convert_gridcoords_to_latlon(sample, rline, grid = 'e'):
    # Program I from Leads-ARI userguide, rewritten from Fortran to Python
    # Conversion constant, degrees to radians
    cdr = 57.29577951

    # Radius and eccentricity of earth (Hughes ellipsiod, km)
    re = 6378.273
    e2 = 0.006693883
    e = np.sqrt(e2)

    # Standard parallel - latitude of no distortion
    slat = 70.
    slat_r = np.radians(slat)
    xlam = -45.

    # Assume grid E
    if grid == 'e':
        y = 1300 - rline
        x = sample

    else:
        y = 1975 - rline
        x = -(2250 - sample)

    rho = np.sqrt(x ** 2 + y ** 2)

    cm = np.cos(slat_r) / np.sqrt(1 - e2 * (np.sin(slat_r)**2))
    t_slat = np.tan((0.25 * np.pi) - (slat / (2 * cdr))) / ((1 - e * np.sin(slat_r)) / (1 + e*np.sin(slat_r))) ** (e / 2)

    t = rho * t_slat / (re * cm)
    chi = (0.5 * np.pi) -2*np.arctan(t)

    alat = (chi 
    + ((0.5 * e2) + (5*e2 ** 2/24)
    + (e2 ** 3/12)) * np.sin(2 * chi)
    + ((7 * e2**2/48) 
    + (29 * e2 ** 3/240)) * np.sin(4 * chi)
    + (7 * e2 ** 3/120) * np.sin(6 * chi))

    lat = alat * cdr
    lon = xlam + np.degrees(np.arctan2(x, -y))

    lon = np.mod(lon, 360)
    near_pole = rho < 0.1
    lat = np.where(near_pole, 90, lat)
    lon = np.where(near_pole, 0, lon)

    return lat, lon

def _load_sr(nc, member = 0):
    tb89v = nc.variables['sr_tb89v'][member, :]

    return tb89v

def _load_ssmis(nc):
    tb89v = nc.variables['tb89v'][0, :]

    return tb89v

def _load_ens(nc):
    tb89v = np.nanmean(nc.variables['sr_tb89v'][:].filled(np.nan), axis = 0)
    return tb89v

def _load_det(nc):
    tb89v = nc.variables["sr_tb89v"][:]

    return tb89v


def generate_cloud_mask(ch3, ch4, ch5):
    mask = np.ones_like(ch4, dtype = bool)

    mask[ch4 < 48] = False

    btd45 = ch4 - ch5
    mask[btd45 > 1.2] = False



    return mask

def validate_against_avhrr_extra_models():
    # Define dataset constants

    grid = "pacific"
    base_font = 16
    PATH_NSIDC0026 = f"{NSIDC_ROOT}/Data/nsidc-0026"
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    det_weights = "arch_transformer_deep_HR_Deterministic_19-23-37-89_10091557"
    mode = weights[-20:-9]

    if grid == "european":
        date = "e05feb1992_1212"
        yyyymmdd = "19920205"
        region_extent = [-15, 40, 75, 90]

        gl_dict = {
            "color": "black",
            "alpha": 0.3,
            "linewidth": 0.5,
            "draw_labels": {"bottom": "x", "right": "x", "left": "y"},
            "y_inline": False,
            "xlabel_style": {"rotation": 45},
            "ylabel_style": {"rotation": 0},
        }

    else:
        # date = "p16jan1992_2114"
        # yyyymmdd = "19920116"
        date = "p20jan1992_1531"
        yyyymmdd = "19920120"
        region_extent = [-158, -124, 70, 84]

        gl_dict = {
            "color": "black",
            "alpha": 0.3,
            "linewidth": 0.5,
            "draw_labels": {"bottom": "y", "right": "x"},
            "y_inline": False,
            "xlabel_style": {"rotation": 45, "fontsize": base_font - 4},
            "ylabel_style": {"rotation": 45, "fontsize": base_font - 4}
        }

    with netCDF4.Dataset(f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc") as nc:
        ens_tb89v = _load_ens(nc)
        lat_hr = nc.variables['lat_hr'][:]
        lon_hr = nc.variables['lon_hr'][:]

    with netCDF4.Dataset(f"{NOWWIND_INFERENCE}/predictions/{mode}/{det_weights}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc") as nc:
        det_tb89v = _load_det(nc)

    with netCDF4.Dataset(f"{NOWWIND_ROOT}/NSIDC/Data/ssmi-f11/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_F11_12.5km_{yyyymmdd}_v6.0.nc") as nc:
        ssmi_tb89v = _load_ssmis(nc)

    with netCDF4.Dataset(f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}/ensmean/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/tic_sic_{yyyymmdd}.nc", "r") as nc:
        ens_masked_labeled_leads = nc.variables['tic'][:]

    with netCDF4.Dataset(f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{det_weights}/det/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/tic_sic_{yyyymmdd}.nc", "r") as nc:
        det_masked_labeled_leads = nc.variables['tic'][:]

    sample_grid, sample_line = np.meshgrid(np.arange(NCOLS), np.arange(NROWS))

    lat, lon = convert_gridcoords_to_latlon(sample_grid, sample_line, grid = date[0])

    # channels = open_channel_image(sorted(glob.glob(f"{PATH_NSIDC0026}/1992/{date}_*.img")))
    channels = open_calibrated_channel_image(sorted(glob.glob(f"{PATH_NSIDC0026}/1992/{date}_*.img")))

    data_proj = ccrs.PlateCarree()
    map_proj = ccrs.NorthPolarStereo(central_longitude=-45, true_scale_latitude=70)

    mosaic_str = """
                 abc
                 fde
                 """

    fig, ax = plt.subplot_mosaic(mosaic_str, figsize = (16, 14), layout = "compressed", per_subplot_kw={
                                                                                "a": {"projection": map_proj},
                                                                                "b": {"projection": map_proj},
                                                                                "c": {"projection": map_proj},
                                                                                "f": {"projection": map_proj},
                                                                                "d": {"projection": map_proj},
                                                                                "e": {"projection": map_proj},
                                                                                },)

    fig.get_layout_engine().set(
        wspace=0.03,
        hspace=0.05,
        w_pad=0.02,
        h_pad=0.02,
    )
        # e grid
        # ax[i].set_extent([0, 2250_000, -1500_000, 1300_000], crs = map_proj)
        # Custom grid
    mosaic_strs = ["a", "b", "c", "d", "e", "f"]

    for mstr in mosaic_strs:
        ax[mstr].set_extent(region_extent, crs = data_proj)

        # avhrr_lsmask = np.clip(np.fromfile(f"{PATH_NSIDC0026}/emap.img", dtype = np.uint8).reshape(NROWS, NCOLS), a_min = 0, a_max = 1)

        # p grid
        # ax[i].set_extent([-2250_000, 0, -825_000, 1975_000], crs = map_proj)
        # Custom grid

        # avhrr_lsmask = np.clip(np.fromfile(f"{PATH_NSIDC0026}/pmap.img", dtype = np.uint8).reshape(NROWS, NCOLS), a_min = 0, a_max = 1)

    tb_vmin = np.min((det_tb89v.min(), ens_tb89v.min(), ssmi_tb89v.min()))
    tb_vmax = np.max((det_tb89v.max(), ens_tb89v.max(), ssmi_tb89v.max()))

    mesh1 = ax['a'].pcolormesh(lon_hr, lat_hr, ssmi_tb89v, transform = data_proj, cmap = "cubehelix", vmin = tb_vmin, vmax = tb_vmax)
    ax['a'].gridlines(color = gl_dict["color"],
                  alpha = gl_dict["alpha"],
                  linewidth = gl_dict["linewidth"],
                  draw_labels = gl_dict["draw_labels"],
                  y_inline = gl_dict["y_inline"],
                  xlabel_style = gl_dict["xlabel_style"],
                  ylabel_style = gl_dict["ylabel_style"],
    )


    # ax1.pcolormesh(lon, lat, np.where(avhrr_lsmask > 0, 1, np.nan), transform = data_proj, cmap = "Reds", alpha = 0.35)
    ax['a'].set_title("SSMI-F11", fontsize = base_font, fontweight = "bold")
    # bar = ax[0].pcolormesh(lon, lat, clear_mask, transform = data_proj, cmap = 'Reds')
    # fig.colorbar(bar, ax = ax[0])
    # ax[1].pcolormesh(lon, lat, channels[2], transform = data_proj)

    # ax2.coastlines(zorder = 4)
    mesh2 = ax['b'].pcolormesh(lon_hr, lat_hr, ens_tb89v, transform = data_proj, cmap = "cubehelix", vmin = tb_vmin, vmax = tb_vmax)
    ax['b'].gridlines(color = gl_dict["color"],
                  alpha = gl_dict["alpha"],
                  linewidth = gl_dict["linewidth"],
                  draw_labels = gl_dict["draw_labels"],
                  y_inline = gl_dict["y_inline"],
                  xlabel_style = gl_dict["xlabel_style"],
                  ylabel_style = gl_dict["ylabel_style"],
    )
    # ax2.pcolormesh(lon_hr, lat_hr, np.where(masked_labeled_leads, 1, np.nan), transform = data_proj, alpha = .4, cmap = "autumn")

    # ax2.add_feature(cfeature.LAND, edgecolor = 'none', facecolor = "#3a3a3a", zorder = 2)
    # ax2.pcolormesh(lon_hr, lat_hr, np.where(masked_labeled_leads, 1, np.nan), transform = data_proj, cmap = "autumn", zorder = 5)

    # ax2.imshow(channels)
    # ax2.imshow(np.where(avhrr_lsmask > 0, 1, np.nan), alpha = 0.35) 
    ax['b'].set_title("Diffusion (Ens. mean)", fontsize = base_font, fontweight = "bold")

    mesh3 = ax['d'].pcolormesh(lon, lat, channels, transform = data_proj, cmap = "Greys_r")
    # ax3.pcolormesh(lon_hr, lat_hr, tb89v, transform = data_proj, cmap = "cubehelix", alpha = 0.3)

    # ax3.pcolormesh(lon_hr, lat_hr, lsmask, transform = ccrs.PlateCarree(), cmap = "Greys")
    # ax3.pcolormesh(lon, lat, np.where(avhrr_lsmask > 0, 1, np.nan), transform = ccrs.PlateCarree(), cmap = "Reds", alpha = 0.35)
    ax['d'].pcolormesh(lon_hr, lat_hr, np.where(ens_masked_labeled_leads, 1, np.nan), transform = data_proj, alpha = .4, cmap = "autumn")
    ax['d'].gridlines(color = gl_dict["color"],
                  alpha = gl_dict["alpha"],
                  linewidth = gl_dict["linewidth"],
                  draw_labels = gl_dict["draw_labels"],
                  y_inline = gl_dict["y_inline"],
                  xlabel_style = gl_dict["xlabel_style"],
                  ylabel_style = gl_dict["ylabel_style"],
    )
    ax['d'].set_title("AVHRR + Ens. mean leads", fontsize = base_font, fontweight = "bold")

    mesh4 = ax['c'].pcolormesh(lon_hr, lat_hr, det_tb89v, transform = data_proj, cmap = "cubehelix", vmin = tb_vmin, vmax = tb_vmax)
    ax['c'].gridlines(color = gl_dict["color"],
                  alpha = gl_dict["alpha"],
                  linewidth = gl_dict["linewidth"],
                  draw_labels = gl_dict["draw_labels"],
                  y_inline = gl_dict["y_inline"],
                  xlabel_style = gl_dict["xlabel_style"],
                  ylabel_style = gl_dict["ylabel_style"],
    )
    ax['c'].set_title("Deterministic", fontsize = base_font, fontweight = "bold")

    lead_cmap = mcolors.ListedColormap("#F18C08")
    mesh5 = ax['e'].pcolormesh(lon, lat, channels, transform = data_proj, cmap = "Greys_r")
    ax['e'].pcolormesh(lon_hr, lat_hr, np.where(det_masked_labeled_leads, 1, np.nan), transform = data_proj, alpha = .3, cmap = lead_cmap)
    ax['e'].gridlines(color = gl_dict["color"],
                  alpha = gl_dict["alpha"],
                  linewidth = gl_dict["linewidth"],
                  draw_labels = gl_dict["draw_labels"],
                  y_inline = gl_dict["y_inline"],
                  xlabel_style = gl_dict["xlabel_style"],
                  ylabel_style = gl_dict["ylabel_style"],
    )
    ax['e'].set_title("AVHRR + Deterministic leads", fontsize = base_font, fontweight = "bold")

    mesh5 = ax['f'].pcolormesh(lon, lat, channels, transform = data_proj, cmap = "Greys_r")
    ax['f'].gridlines(color = gl_dict["color"],
                  alpha = gl_dict["alpha"],
                  linewidth = gl_dict["linewidth"],
                  draw_labels = gl_dict["draw_labels"],
                  y_inline = gl_dict["y_inline"],
                  xlabel_style = gl_dict["xlabel_style"],
                  ylabel_style = gl_dict["ylabel_style"],
    )
    ax['f'].set_title("AVHRR Channel 4 (Thermal IR)", fontsize = base_font, fontweight = "bold")

    cbar_tb = fig.colorbar(mesh2, ax = [ax['a'], ax['b'], ax['c']], location = "left", orientation = "vertical", fraction = 0.035, pad = 0.03, shrink = 0.9)
    cbar_tb.set_label("Brightness Temp. 89V [K]", fontsize = base_font - 2)
    cbar_tb.ax.tick_params(labelsize = base_font - 4)

    cbar_ch4 = fig.colorbar(mesh3, ax = [ax['f'], ax['e'], ax['d']], location = "left", orientation = "vertical", fraction = 0.035, pad = 0.03, shrink = 0.9)
    cbar_ch4.set_label("Brightness Temp. [C]", fontsize = base_font - 2)
    cbar_ch4.ax.tick_params(labelsize = base_font - 4)

    lead_patch = mpatches.Patch(facecolor = plt.get_cmap("autumn")(1), alpha = 0.4, edgecolor = "none", label = "Detected leads")
    ax['e'].legend(handles = [lead_patch], loc = "lower left", fontsize = base_font - 4, framealpha = 0.8)
    ax['d'].legend(handles = [lead_patch], loc = "lower left", fontsize = base_font - 4, framealpha = 0.8)

    fig.savefig(f"{PROJECT_ROOT}/NSIDC/figures/det_ens_1992leads.png", dpi = 300, bbox_inches = "tight")

def validate_against_avhrr_alt(fig, ax1, ax2, ax3, grid = "pacific", base_font = 16):
    # Define dataset constants
    PATH_NSIDC0026 = f"{NSIDC_ROOT}/Data/nsidc-0026"
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]

    if grid == "european":
        date = "e05feb1992_1212"
        yyyymmdd = "19920205"
        region_extent = [-15, 40, 75, 90]

        gl_dict = {
            "color": "black",
            "alpha": 0.3,
            "linewidth": 0.5,
            "draw_labels": {"bottom": "x", "right": "x", "left": "y"},
            "y_inline": False,
            "xlabel_style": {"rotation": 45},
            "ylabel_style": {"rotation": 0},
        }

    else:
        # date = "p16jan1992_2114"
        # yyyymmdd = "19920116"
        date = "p20jan1992_1531"
        yyyymmdd = "19920120"
        region_extent = [-158, -124, 70, 84]

        gl_dict = {
            "color": "black",
            "alpha": 0.3,
            "linewidth": 0.5,
            "draw_labels": {"bottom": "y", "right": "x"},
            "y_inline": False,
            "xlabel_style": {"rotation": 45},
            "ylabel_style": {"rotation": 45}
        }

    with netCDF4.Dataset(f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc") as nc:
        tb89v = _load_sr(nc)
        lat_hr = nc.variables['lat_hr'][:]
        lon_hr = nc.variables['lon_hr'][:]

    with netCDF4.Dataset(f"{NOWWIND_ROOT}/NSIDC/Data/ssmi-f11/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_F11_12.5km_{yyyymmdd}_v6.0.nc") as nc:
        ssmi_tb89v = _load_ssmis(nc)

    with netCDF4.Dataset(f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}/sr/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/tic_sic_{yyyymmdd}.nc", "r") as nc:
        masked_labeled_leads = nc.variables['tic'][:]


    sample_grid, sample_line = np.meshgrid(np.arange(NCOLS), np.arange(NROWS))

    lat, lon = convert_gridcoords_to_latlon(sample_grid, sample_line, grid = date[0])

    # channels = open_channel_image(sorted(glob.glob(f"{PATH_NSIDC0026}/1992/{date}_*.img")))
    channels = open_calibrated_channel_image(sorted(glob.glob(f"{PATH_NSIDC0026}/1992/{date}_*.img")))

    data_proj = ccrs.PlateCarree()

        # e grid
        # ax[i].set_extent([0, 2250_000, -1500_000, 1300_000], crs = map_proj)
        # Custom grid
    ax1.set_extent(region_extent, crs = data_proj)
    ax2.set_extent(region_extent, crs = data_proj)
    ax3.set_extent(region_extent, crs = data_proj)

        # avhrr_lsmask = np.clip(np.fromfile(f"{PATH_NSIDC0026}/emap.img", dtype = np.uint8).reshape(NROWS, NCOLS), a_min = 0, a_max = 1)

        # p grid
        # ax[i].set_extent([-2250_000, 0, -825_000, 1975_000], crs = map_proj)
        # Custom grid

        # avhrr_lsmask = np.clip(np.fromfile(f"{PATH_NSIDC0026}/pmap.img", dtype = np.uint8).reshape(NROWS, NCOLS), a_min = 0, a_max = 1)

    tb_vmin = np.min((tb89v.min(), ssmi_tb89v.min()))
    tb_vmax = np.max((tb89v.max(), ssmi_tb89v.max()))

    mesh1 = ax1.pcolormesh(lon_hr, lat_hr, ssmi_tb89v, transform = data_proj, cmap = "cubehelix", vmin = tb_vmin, vmax = tb_vmax)
    ax1.gridlines(color = gl_dict["color"],
                  alpha = gl_dict["alpha"],
                  linewidth = gl_dict["linewidth"],
                  draw_labels = gl_dict["draw_labels"],
                  y_inline = gl_dict["y_inline"],
                  xlabel_style = gl_dict["xlabel_style"],
                  ylabel_style = gl_dict["ylabel_style"],
    )


    # ax1.pcolormesh(lon, lat, np.where(avhrr_lsmask > 0, 1, np.nan), transform = data_proj, cmap = "Reds", alpha = 0.35)
    ax1.set_title("SSMI-F11", fontsize = base_font, fontweight = "bold")
    # bar = ax[0].pcolormesh(lon, lat, clear_mask, transform = data_proj, cmap = 'Reds')
    # fig.colorbar(bar, ax = ax[0])
    # ax[1].pcolormesh(lon, lat, channels[2], transform = data_proj)

    # ax2.coastlines(zorder = 4)
    mesh2 = ax2.pcolormesh(lon_hr, lat_hr, tb89v, transform = data_proj, cmap = "cubehelix", vmin = tb_vmin, vmax = tb_vmax)
    ax2.gridlines(color = gl_dict["color"],
                  alpha = gl_dict["alpha"],
                  linewidth = gl_dict["linewidth"],
                  draw_labels = gl_dict["draw_labels"],
                  y_inline = gl_dict["y_inline"],
                  xlabel_style = gl_dict["xlabel_style"],
                  ylabel_style = gl_dict["ylabel_style"],
    )
    # ax2.pcolormesh(lon_hr, lat_hr, np.where(masked_labeled_leads, 1, np.nan), transform = data_proj, alpha = .4, cmap = "autumn")

    # ax2.add_feature(cfeature.LAND, edgecolor = 'none', facecolor = "#3a3a3a", zorder = 2)
    # ax2.pcolormesh(lon_hr, lat_hr, np.where(masked_labeled_leads, 1, np.nan), transform = data_proj, cmap = "autumn", zorder = 5)

    # ax2.imshow(channels)
    # ax2.imshow(np.where(avhrr_lsmask > 0, 1, np.nan), alpha = 0.35) 
    ax2.set_title("Diffusion (single member)", fontsize = base_font, fontweight = "bold")

    mesh3 = ax3.pcolormesh(lon, lat, channels, transform = data_proj, cmap = "Greys_r")
    # ax3.pcolormesh(lon_hr, lat_hr, tb89v, transform = data_proj, cmap = "cubehelix", alpha = 0.3)

    # ax3.pcolormesh(lon_hr, lat_hr, lsmask, transform = ccrs.PlateCarree(), cmap = "Greys")
    # ax3.pcolormesh(lon, lat, np.where(avhrr_lsmask > 0, 1, np.nan), transform = ccrs.PlateCarree(), cmap = "Reds", alpha = 0.35)
    ax3.pcolormesh(lon_hr, lat_hr, np.where(masked_labeled_leads, 1, np.nan), transform = data_proj, alpha = .4, cmap = "autumn")
    ax3.gridlines(color = gl_dict["color"],
                  alpha = gl_dict["alpha"],
                  linewidth = gl_dict["linewidth"],
                  draw_labels = gl_dict["draw_labels"],
                  y_inline = gl_dict["y_inline"],
                  xlabel_style = gl_dict["xlabel_style"],
                  ylabel_style = gl_dict["ylabel_style"],
    )
    ax3.set_title("AVHRR Channel 4 (Thermal IR)", fontsize = base_font, fontweight = "bold")

    cbar_tb = fig.colorbar(mesh2, ax = [ax1, ax2], location = "left", orientation = "vertical", fraction = 0.05, pad = 0.001, shrink = 0.9)
    cbar_tb.set_label("Brightness Temp. 89V [K]", fontsize = base_font - 2)
    cbar_tb.ax.tick_params(labelsize = base_font - 4)

    cbar_ch4 = fig.colorbar(mesh3, ax = ax3, orientation = "vertical", fraction = 0.05, pad = 0.01, shrink = 0.9)
    cbar_ch4.set_label("Brightness Temp. [C]", fontsize = base_font - 2)
    cbar_ch4.ax.tick_params(labelsize = base_font - 4)

    lead_patch = mpatches.Patch(facecolor = plt.get_cmap("autumn")(1), alpha = 0.4, edgecolor = "none", label = "Detected leads")
    ax3.legend(handles = [lead_patch], loc = "lower left", fontsize = base_font - 4, framealpha = 0.8)

    return fig, ax1, ax2, ax3


def validate_against_avhrr(fig, ax1, ax2, ax3, grid = "pacific", base_font = 16):
    # Define dataset constants
    PATH_NSIDC0026 = f"{NSIDC_ROOT}/Data/nsidc-0026"
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]

    if grid == "european":
        date = "e05feb1992_1212"
        yyyymmdd = "19920205"
        region_extent = [-15, 40, 75, 90]

        gl_dict = {
            "color": "black",
            "alpha": 0.3,
            "linewidth": 0.5,
            "draw_labels": {"bottom": "x", "right": "x", "left": "y"},
            "y_inline": False,
            "xlabel_style": {"rotation": 45},
            "ylabel_style": {"rotation": 0},
        }

    else:
        # date = "p16jan1992_2114"
        # yyyymmdd = "19920116"
        date = "p20jan1992_1531"
        yyyymmdd = "19920120"
        region_extent = [-158, -124, 70, 84]

        gl_dict = {
            "color": "black",
            "alpha": 0.3,
            "linewidth": 0.5,
            "draw_labels": {"bottom": "y", "right": "x"},
            "y_inline": False,
            "xlabel_style": {"rotation": 45},
            "ylabel_style": {"rotation": 45}
        }

    with netCDF4.Dataset(f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc") as nc:
        tb89v = _load_sr(nc)
        lat_hr = nc.variables['lat_hr'][:]
        lon_hr = nc.variables['lon_hr'][:]

    with netCDF4.Dataset(f"{NOWWIND_ROOT}/NSIDC/Data/ssmi-f11/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/NSIDC0001_TB_PS_N_F11_12.5km_{yyyymmdd}_v6.0.nc") as nc:
        ssmi_tb89v = _load_ssmis(nc)

    with netCDF4.Dataset(f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}/sr/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/tic_sic_{yyyymmdd}.nc", "r") as nc:
        masked_labeled_leads = nc.variables['tic'][:]


    sample_grid, sample_line = np.meshgrid(np.arange(NCOLS), np.arange(NROWS))

    lat, lon = convert_gridcoords_to_latlon(sample_grid, sample_line, grid = date[0])

    # channels = open_channel_image(sorted(glob.glob(f"{PATH_NSIDC0026}/1992/{date}_*.img")))
    channels = open_calibrated_channel_image(sorted(glob.glob(f"{PATH_NSIDC0026}/1992/{date}_*.img")))

    data_proj = ccrs.PlateCarree()

        # e grid
        # ax[i].set_extent([0, 2250_000, -1500_000, 1300_000], crs = map_proj)
        # Custom grid
    ax1.set_extent(region_extent, crs = data_proj)
    ax2.set_extent(region_extent, crs = data_proj)
    ax3.set_extent(region_extent, crs = data_proj)

        # avhrr_lsmask = np.clip(np.fromfile(f"{PATH_NSIDC0026}/emap.img", dtype = np.uint8).reshape(NROWS, NCOLS), a_min = 0, a_max = 1)

        # p grid
        # ax[i].set_extent([-2250_000, 0, -825_000, 1975_000], crs = map_proj)
        # Custom grid

        # avhrr_lsmask = np.clip(np.fromfile(f"{PATH_NSIDC0026}/pmap.img", dtype = np.uint8).reshape(NROWS, NCOLS), a_min = 0, a_max = 1)

    tb_vmin = np.min((tb89v.min(), ssmi_tb89v.min()))
    tb_vmax = np.max((tb89v.max(), ssmi_tb89v.max()))

    mesh1 = ax1.pcolormesh(lon_hr, lat_hr, ssmi_tb89v, transform = data_proj, cmap = "cubehelix", vmin = tb_vmin, vmax = tb_vmax)
    ax1.gridlines(color = gl_dict["color"],
                  alpha = gl_dict["alpha"],
                  linewidth = gl_dict["linewidth"],
                  draw_labels = gl_dict["draw_labels"],
                  y_inline = gl_dict["y_inline"],
                  xlabel_style = gl_dict["xlabel_style"],
                  ylabel_style = gl_dict["ylabel_style"],
    )


    # ax1.pcolormesh(lon, lat, np.where(avhrr_lsmask > 0, 1, np.nan), transform = data_proj, cmap = "Reds", alpha = 0.35)
    ax1.set_title("SSMI-F11 Tb 89v", fontsize = base_font, fontweight = "bold")
    # bar = ax[0].pcolormesh(lon, lat, clear_mask, transform = data_proj, cmap = 'Reds')
    # fig.colorbar(bar, ax = ax[0])
    # ax[1].pcolormesh(lon, lat, channels[2], transform = data_proj)

    # ax2.coastlines(zorder = 4)
    mesh2 = ax2.pcolormesh(lon_hr, lat_hr, tb89v, transform = data_proj, cmap = "cubehelix", vmin = tb_vmin, vmax = tb_vmax)
    ax2.gridlines(color = gl_dict["color"],
                  alpha = gl_dict["alpha"],
                  linewidth = gl_dict["linewidth"],
                  draw_labels = gl_dict["draw_labels"],
                  y_inline = gl_dict["y_inline"],
                  xlabel_style = gl_dict["xlabel_style"],
                  ylabel_style = gl_dict["ylabel_style"],
    )
    # ax2.pcolormesh(lon_hr, lat_hr, np.where(masked_labeled_leads, 1, np.nan), transform = data_proj, alpha = .4, cmap = "autumn")

    # ax2.add_feature(cfeature.LAND, edgecolor = 'none', facecolor = "#3a3a3a", zorder = 2)
    # ax2.pcolormesh(lon_hr, lat_hr, np.where(masked_labeled_leads, 1, np.nan), transform = data_proj, cmap = "autumn", zorder = 5)

    # ax2.imshow(channels)
    # ax2.imshow(np.where(avhrr_lsmask > 0, 1, np.nan), alpha = 0.35) 
    ax2.set_title("Diffusion Tb 89v", fontsize = base_font, fontweight = "bold")

    mesh3 = ax3.pcolormesh(lon, lat, channels, transform = data_proj, cmap = "Greys_r")
    # ax3.pcolormesh(lon_hr, lat_hr, tb89v, transform = data_proj, cmap = "cubehelix", alpha = 0.3)

    # ax3.pcolormesh(lon_hr, lat_hr, lsmask, transform = ccrs.PlateCarree(), cmap = "Greys")
    # ax3.pcolormesh(lon, lat, np.where(avhrr_lsmask > 0, 1, np.nan), transform = ccrs.PlateCarree(), cmap = "Reds", alpha = 0.35)
    lead_cmap = mcolors.ListedColormap("#f18c08")
    ax3.pcolormesh(lon_hr, lat_hr, np.where(masked_labeled_leads, 1, np.nan), transform = data_proj, alpha = .3, cmap = lead_cmap)
    ax3.gridlines(color = gl_dict["color"],
                  alpha = gl_dict["alpha"],
                  linewidth = gl_dict["linewidth"],
                  draw_labels = gl_dict["draw_labels"],
                  y_inline = gl_dict["y_inline"],
                  xlabel_style = gl_dict["xlabel_style"],
                  ylabel_style = gl_dict["ylabel_style"],
    )
    ax3.set_title("AVHRR Channel 4 (Thermal IR)", fontsize = base_font, fontweight = "bold")

    cbar_tb = fig.colorbar(mesh2, ax = [ax1, ax2], location = "left", orientation = "vertical", fraction = 0.05, pad = 0.001, shrink = 0.9)
    cbar_tb.set_label("Brightness Temp. 89V [K]", fontsize = base_font - 2)
    cbar_tb.ax.tick_params(labelsize = base_font - 4)

    cbar_ch4 = fig.colorbar(mesh3, ax = ax3, orientation = "vertical", fraction = 0.05, pad = 0.01, shrink = 0.9)
    cbar_ch4.set_label("Brightness Temp. [C]", fontsize = base_font - 2)
    cbar_ch4.ax.tick_params(labelsize = base_font - 4)

    lead_patch = mpatches.Patch(facecolor = plt.get_cmap(lead_cmap)(1), alpha = 0.4, edgecolor = "none", label = "Detected leads")
    ax3.legend(handles = [lead_patch], loc = "lower left", fontsize = base_font - 4, framealpha = 0.8)

    return fig, ax1, ax2, ax3



def main():
    # Define dataset constants
    # NCOLS = 2250
    # NROWS = 2800

    PATH_NSIDC0026 = f"{NSIDC_ROOT}/Data/nsidc-0026"
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]
    # date = "e05feb1992_1212"
    # yyyymmdd = "19920205"
    date = "p20jan1992_1531"
    yyyymmdd = "19920120"


    # Read in inference leads
    with netCDF4.Dataset(f"{NSIDC_HR_DATA_ROOT}/NSIDC-0780_SeaIceRegions_PS-N6.25km_v1.0.nc", 'r') as nc_land:
        lsmask = np.where(nc_land.variables["sea_ice_region_surface_mask"][:] >= 30, 1, 0)
        seaiceregion = np.where((nc_land.variables['sea_ice_region'][:] >= 1) & (nc_land.variables['sea_ice_region'][:] <= 12), nc_land.variables['sea_ice_region'][:], 0)

        # Dilated lsmask to remove coastal margins
        dilated_lsmask = ndimage.binary_dilation(lsmask, iterations = 2)


    regridder = get_regridder(f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc")
    with netCDF4.Dataset(f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc") as nc:
        tb19v, tb19h, tb23v, tb37v, tb89v = _load_sr(nc, regridder, lsmask)
        lat_hr = nc.variables['lat_hr'][:]
        lon_hr = nc.variables['lon_hr'][:]
 

    with netCDF4.Dataset(f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}/sr/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/tic_sic_{yyyymmdd}.nc", "r") as nc:
        sic = nc.variables['sic'][:]
        masked_labeled_leads = nc.variables['tic'][:]


    emask = np.fromfile(f"{PATH_NSIDC0026}/emask.img", dtype = np.int8).reshape(NROWS, NCOLS)
    sample_grid, sample_line = np.meshgrid(np.arange(NCOLS), np.arange(NROWS))

    lat, lon = convert_gridcoords_to_latlon(sample_grid, sample_line, grid = date[0])


    # date = "e23oct1992_0900"
    # channels = open_channel_image(sorted(glob.glob(f"{PATH_NSIDC0026}/1992/e02feb1992_1106_*.img")))
    channels = open_channel_image(sorted(glob.glob(f"{PATH_NSIDC0026}/1992/{date}_*.img")))
    calibrated_channels = open_calibrated_channel_image(sorted(glob.glob(f"{PATH_NSIDC0026}/1992/{date}_*.img")))

    # clear_mask = generate_cloud_mask(calibrated_channels[2], calibrated_channels[3], calibrated_channels[4])

    # avhrr_leads = Lindsay_leads(channels[3], channels[4])


    # exit()

    map_proj = ccrs.NorthPolarStereo(central_longitude = -45, true_scale_latitude = 70)
    data_proj = ccrs.PlateCarree()

    fig, ax = plt.subplots(1, 3, figsize=(19, 18), subplot_kw = {"projection": map_proj})
    for i in range(3):
        # e grid
        # ax[i].set_extent([0, 2250_000, -1500_000, 1300_000], crs = map_proj)
        # Custom grid
        # ax[i].set_extent([-15, 40, 75, 90], crs = data_proj)

        # p grid
        # ax[i].set_extent([-2250_000, 0, -825_000, 1975_000], crs = map_proj)
        # Custom grid
        ax[i].set_extent([-158, -124, 70, 84], crs = data_proj)


    ax[0].pcolormesh(lon_hr, lat_hr, tb89v, transform = data_proj, cmap = cmocean.cm.thermal)
    ax[0].set_title("Diffusion Tb 89V")
    # bar = ax[0].pcolormesh(lon, lat, clear_mask, transform = data_proj, cmap = 'Reds')
    # fig.colorbar(bar, ax = ax[0])
    # ax[1].pcolormesh(lon, lat, channels[2], transform = data_proj)

    ax[1].pcolormesh(lon_hr, lat_hr, sic, transform = data_proj, cmap = cmocean.cm.ice)
    ax[1].pcolormesh(lon_hr, lat_hr, np.where(masked_labeled_leads, 1, np.nan), transform = data_proj, cmap = "autumn")
    # ax[1].set_title("Diffusion derived leads / sic")

    ax[2].pcolormesh(lon, lat, channels[3], transform = data_proj)
    ax[2].pcolormesh(lon_hr, lat_hr, np.where(masked_labeled_leads, 1, np.nan), transform = data_proj, alpha = .4, cmap = "autumn")
    ax[2].set_title("AVHRR Channel 4 (Thermal IR)")


    fig.savefig(f"{NSIDC_ROOT}/Data/figures/{date.split("_")[0]}.png", bbox_inches = 'tight')
    


if __name__ == "__main__":
    # main()
    validate_against_avhrr_extra_models()