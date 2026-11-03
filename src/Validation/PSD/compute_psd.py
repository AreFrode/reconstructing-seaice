# Compute Power Spectral Density from gridded satellite brightness temp
# Author: Are Frode Kvanum
# Date: 27.02.2026
import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import os
import glob
import scipy
import netCDF4
import cmocean
import copy
import numpy as np

from matplotlib import patches
from matplotlib import ticker as mticker
from matplotlib import pyplot as plt
from cartopy import crs as ccrs

from config.paths import PATH_INFERENCE

def plot_subdomain_and_psd(fields, lat, lon, yyyymmdd):
    # map_proj = ccrs.LambertAzimuthalEqualArea(central_longitude=0., central_latitude= 90.)
    map_proj = ccrs.NorthPolarStereo(central_longitude= -45)
    data_proj = ccrs.PlateCarree()

    lon_top = lon.copy()
    lon_top[lon_top < 0] += 360

    x_start = 215
    x_end = 345

    y_start = 390
    y_end = 480

    lat_sub = lat[y_start:y_end, x_start:x_end]
    lon_sub = lon[y_start:y_end, x_start:x_end]

    vmin = np.nanmin(fields[1])
    vmax = np.nanmax(fields[1])

    fig, ax = plt.subplot_mosaic('''
                                 .11.
                                 3456
                                 .AA.
                                 ''',
                                 per_subplot_kw={
                                     ('1','3','4','5', '6'): {'projection': map_proj},
                                     'A': {}
                                     },
                                 figsize = (10, 10))
    # cmap = copy.copy(cmocean.cm.ice)
    cmap = 'cubehelix'
    # cmap.set_bad('beige')
    ax[f"1"].pcolormesh(lon, lat, fields[1], cmap = cmap, transform = data_proj, vmin = vmin, vmax = vmax)
    ax['1'].set_title(f'AMSR2 {yyyymmdd}')

    # Top
    ax[f"1"].plot(
        lon_top[y_start, x_start:x_end],
        lat[y_start, x_start:x_end],
        color="red",
        linewidth=2,
        transform=data_proj,
    )
    # Bottom
    ax[f"1"].plot(
        lon[y_end-1, x_start:x_end],
        lat[y_end-1, x_start:x_end],
        color="red",
        linewidth=2,
        transform=data_proj,
    )
    # Left
    ax[f"1"].plot(
        lon[y_start:y_end, x_start],
        lat[y_start:y_end, x_start],
        color="red",
        linewidth=2,
        transform=data_proj,
    )

    # Right
    ax[f"1"].plot(
        lon[y_start:y_end, x_end-1],
        lat[y_start:y_end, x_end-1],
        color="red",
        linewidth=2,
        transform=data_proj,
    )


    for i in range(4):
        ax[f"{i+3}"].pcolormesh(lon_sub, lat_sub, fields[i][y_start:y_end, x_start:x_end], vmin = vmin, vmax= vmax, cmap = cmap, transform = data_proj)

    ax['3'].set_title('SSMIS')
    ax['4'].set_title('AMSR2')
    ax['5'].set_title('Diffusion Control')
    ax['6'].set_title('Diffusion Ens.mean')

    ssmi_sub = fields[0][y_start:y_end, x_start:x_end]
    amsr_sub = fields[1][y_start:y_end, x_start:x_end]
    control_sub = fields[2][y_start:y_end, x_start:x_end]
    ens_mean_sub = fields[3][y_start:y_end, x_start:x_end]

    ssmi_k_rad, ssmi_psd_radial = compute_psd(ssmi_sub, 12.5)
    amsr_k_rad, amsr_psd_radial = compute_psd(amsr_sub, 12.5)
    control_k_rad, control_psd_radial = compute_psd(control_sub, 12.5)
    ens_mean_k_rad, ens_mean_psd_radial = compute_psd(ens_mean_sub, 12.5)

    lower_wavelimit = 25
    upper_wavelimit = 250

    ssmi_valid = np.where(np.logical_and(ssmi_k_rad >= lower_wavelimit, ssmi_k_rad <= upper_wavelimit))
    ax['A'].loglog(ssmi_k_rad[ssmi_valid], ssmi_psd_radial[ssmi_valid], label = 'SSMIS')
    amsr_valid = np.where(np.logical_and(amsr_k_rad >= lower_wavelimit, amsr_k_rad <= upper_wavelimit))
    ax['A'].loglog(amsr_k_rad[amsr_valid], amsr_psd_radial[amsr_valid], label = 'AMSR2')
    control_valid = np.where(np.logical_and(control_k_rad >= lower_wavelimit, control_k_rad <= upper_wavelimit))
    ax['A'].loglog(control_k_rad[control_valid], control_psd_radial[control_valid], label = 'Diffusion Control')
    ens_mean_valid = np.where(np.logical_and(ens_mean_k_rad >= lower_wavelimit, ens_mean_k_rad <= upper_wavelimit))
    ax['A'].loglog(ens_mean_k_rad[ens_mean_valid], ens_mean_psd_radial[ens_mean_valid], label = 'Diffusion Ensemble Mean')

    ax['A'].legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol = 2)
    ax['A'].set_ylabel('PSD')
    ax['A'].set_title('Power Spectral Density')
    ax['A'].grid(True, which = 'major', alpha =.3)
    ax['A'].set_xlabel('Wavelength [km]')
    ax['A'].invert_xaxis()

    ticks = [25, 50, 100, 150, 200, 250]
    ax['A'].set_xticks(ticks)
    ax['A'].set_xticklabels([f"{t:.0f}" for t in ticks])
    ax['A'].xaxis.set_minor_locator(mticker.NullLocator())

    fig.tight_layout()
    fig.subplots_adjust(bottom = 0.08)

    os.makedirs(f"{yyyymmdd[:4]}/{yyyymmdd[4:6]}", exist_ok = True)
    fig.savefig(f'{yyyymmdd[:4]}/{yyyymmdd[4:6]}/psd_comparisson.png', bbox_inches = 'tight')


def compute_psd(field, dx, n_bins = 100):
    ny, nx = field.shape
    window = np.outer(scipy.signal.windows.hann(ny), scipy.signal.windows.hann(nx))
    field_w = (field - np.mean(field)) * window

    ft = scipy.fft.fftshift(scipy.fft.fft2(field_w))

    psd_2d = (np.abs(ft) ** 2) * (dx ** 2) / (nx * ny)
    psd_2d /= np.mean(window ** 2)

    kx = scipy.fft.fftshift(scipy.fft.fftfreq(nx, d = dx))
    ky = scipy.fft.fftshift(scipy.fft.fftfreq(ny, d = dx))

    KX, KY = np.meshgrid(kx, ky)
    K = np.sqrt(KX ** 2 + KY ** 2)

    k_max = K.max()
    bin_labels = np.floor(K / k_max * n_bins).astype(int)
    bin_labels = np.clip(bin_labels, 0, n_bins - 1)

    label_indices = np.arange(n_bins)
    psd_1d = scipy.ndimage.mean(psd_2d, labels = bin_labels, index = label_indices)

    k_bins = (label_indices + 0.5) * k_max / n_bins
    return  1. / np.array(k_bins), np.array(psd_1d)

def main():
    # PATH_DATA = f"{PATH_INFERENCE}/predictions/dual_channels/arch_depth_baseline_09031745/2020/03/15/SR-AMSRSSMI_nh-ease-125_2020031512.nc"

    yyyymmdd = "20240319"
    # yyyymmdd = "20240919"
    # PATH_DATA = f"{PATH_INFERENCE}/predictions/19-37-89/arch_transformer_deep_19-37-89_15051538/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc"
    # PATH_DATA = f"{PATH_INFERENCE}/predictions/19-37-89/arch_transformer_deep_19-37-89_25050017/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc"
    PATH_DATA = f"{PATH_INFERENCE}/predictions/19-37-89/arch_transformer_deep_19-37-89_11061932/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:]}/SR-AMSRSSMI_nh-PS-125_{yyyymmdd}12.nc"

    with netCDF4.Dataset(PATH_DATA, 'r') as nc:
        lat = nc.variables['lat'][:]
        lon = nc.variables['lon'][:]
        ssmi = nc.variables['ssmi_tb37v'][:]
        amsr = nc.variables['amsr_tb37v'][:]
        control = nc.variables['sr_tb37v'][0, :]
        ens_mean = nc.variables['ensemble_mean_tb37v'][:]

        # ssmi = nc.variables['ssmi_sic'][:]
        # amsr = nc.variables['amsr_sic'][:]
        # control = nc.variables['sr_sic'][0, :]
        # ens_mean = nc.variables['ensemble_mean_sic'][:]


    plot_subdomain_and_psd([ssmi, amsr, control, ens_mean], lat, lon, yyyymmdd)



if __name__ == "__main__":
    main()
