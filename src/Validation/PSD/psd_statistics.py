import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import pickle
import os
import glob
import netCDF4
import numpy as np

from tqdm import tqdm
from statsmodels.tsa.stattools import acf
from matplotlib import pyplot as plt, ticker as mticker
from config.paths import NOWWIND_INFERENCE

from Validation.PSD.compute_psd import compute_psd


def effective_sample_size(x, nlags = 100):
    r = acf(x, nlags = nlags)
    tau = 1 + 2 * np.sum(r[1:nlags])
    return len(x) / max(tau, 1.0)

def compute_psd_statistics(files, files_det, channel_str, dx = 6.25, year_str = "2024"):
    nbins = 100

    ssmi24_k_rad = np.zeros(nbins)
    ssmi24_psd_radial = np.zeros((len(files), nbins))

    amsr24_k_rad = np.zeros(nbins)
    amsr24_psd_radial = np.zeros((len(files), nbins))

    sr24_k_rad = np.zeros(nbins)
    sr24_psd_radial = np.zeros((len(files), nbins))

    ensmean_k_rad = np.zeros(nbins)
    ensmean_psd_radial = np.zeros((len(files), nbins))

    det_k_rad = np.zeros(nbins)
    det_psd_radial = np.zeros((len(files), nbins))
    results = {}

    for i, (file, det_file) in tqdm(enumerate(zip(files, files_det)), total = len(files)):
        with netCDF4.Dataset(file, 'r') as nc:
            ssmi24_89v = nc.variables[f'ssmi_tb{channel_str}'][:]
            amsr24_89v = nc.variables[f'amsr_tb{channel_str}'][:]
            sr24_89v = nc.variables[f'sr_tb{channel_str}'][0]
            ensmean_89v = np.mean(nc.variables[f'sr_tb{channel_str}'][:], axis = 0)


        with netCDF4.Dataset(det_file, 'r') as nc:
            det_89v = nc.variables[f'sr_tb{channel_str}'][:]

        ssmi24_k_rad, ssmi24_psd_radial[i] = compute_psd(ssmi24_89v, dx)
        amsr24_k_rad, amsr24_psd_radial[i] = compute_psd(amsr24_89v, dx)
        sr24_k_rad,   sr24_psd_radial[i]   = compute_psd(sr24_89v,   dx)
        ensmean_k_rad, ensmean_psd_radial[i] = compute_psd(ensmean_89v, dx)
        det_k_rad,   det_psd_radial[i]   = compute_psd(det_89v,   dx)

    for name, psd, k_rad in [("SSMIS", ssmi24_psd_radial, ssmi24_k_rad),
                            ("AMSR2", amsr24_psd_radial, amsr24_k_rad),
                            ("Diffusion", sr24_psd_radial, sr24_k_rad),
                            ("Ens. mean", ensmean_psd_radial, ensmean_k_rad),
                            ("Deterministic", det_psd_radial, det_k_rad)]:
        n_eff = np.array([effective_sample_size(psd[:, i]) for i in range(psd.shape[1])])
        results[name] = {
            'mean': np.mean(psd, axis = 0),
            'std': np.std(psd, axis = 0),
            "k_rad": k_rad,
            "n_eff": n_eff,
        }
        results[name]["se"] = results[name]["std"] / np.sqrt(results[name]["n_eff"])

    with open(f"{PROJECT_ROOT}/Validation/PSD/psd_statistics/{year_str}_{channel_str}.p", "wb") as fp:
        pickle.dump(results, fp, protocol=pickle.HIGHEST_PROTOCOL)

    return results

def resolution_enhancement(fig, ax1, ax2, ax3, base_font = 16):
    PATH_DATA_24 = f"{NOWWIND_INFERENCE}/predictions/19-23-37-89/arch_transformer_deep_HR_19-23-37-89_10082035/2024"

    PATH_DET = f"{NOWWIND_INFERENCE}/predictions/19-23-37-89/arch_transformer_deep_HR_Deterministic_19-23-37-89_10091557/2024"

    files = sorted(glob.glob(f"{PATH_DATA_24}/*/*/*.nc"))
    files_det = sorted(glob.glob(f"{PATH_DET}/*/*/*.nc"))

    channel_str_19 = "19v"
    channel_str_37 = "37v"
    channel_str_89 = "89v"

    try:
        with open(f"{PROJECT_ROOT}/Validation/PSD/psd_statistics/2024_{channel_str_19}.p", "rb") as fp:
            results_19 = pickle.load(fp)

    except FileNotFoundError:
        results_19 = compute_psd_statistics(files, files_det, channel_str_19, 12.5, "2024")

    try:
        with open(f"{PROJECT_ROOT}/Validation/PSD/psd_statistics/2024_{channel_str_37}.p", "rb") as fp:
            results_37 = pickle.load(fp)

    except FileNotFoundError:
        results_37 = compute_psd_statistics(files, files_det, channel_str_37, 12.5, "2024")

    try:
        with open(f"{PROJECT_ROOT}/Validation/PSD/psd_statistics/2024_{channel_str_89}.p", "rb") as fp:
            results_89 = pickle.load(fp)

    except FileNotFoundError:
        results_89 = compute_psd_statistics(files, files_det, channel_str_89, 6.25, "2024")


    colors = {"SSMIS": "#56B4E9", "AMSR2": "#E69F00", "Diffusion": "#CC79A7", "Deterministic": "#D66E00", "Ens. mean": "#009E73"}
    upper_wavelimit = 250
    ticks = [12.5, 25, 50, 100, 150, 200, 250]

    for channel_str, ax, results, dx in zip(["19V", "37V", "89V"], [ax1, ax2, ax3], [results_19, results_37, results_89], [12.5, 12.5, 6.25]):
        lower_wavelimit = 2 * dx
        for name, res in results.items():
            valid_data = np.where(np.logical_and(res["k_rad"] >= lower_wavelimit, res["k_rad"] <= upper_wavelimit))
            ax.loglog(res["k_rad"][valid_data], res["mean"][valid_data], color = colors[name], label = name)

            ax.fill_between(res["k_rad"][valid_data],
                            res["mean"][valid_data] - 1.96 * res["se"][valid_data],
                            res["mean"][valid_data] + 1.96 * res["se"][valid_data],
                            alpha = 0.25, color = colors[name])

        ax.set_ylabel(f'Power Spectral Density {channel_str}', fontsize = base_font - 2)
        # ax.set_title('Power Spectral Density', fontsize = base_font, fontweight = "bold")
        ax.grid(True, which ='major', alpha = .3)
        ax.invert_xaxis()

        ax.set_xticks(ticks[:-1])
        ax.set_xticklabels([f"{t:.1f}" if i == 0 else f"{t:.0f}" for i, t in enumerate(ticks[:-1])], fontsize = base_font - 3)
        ax.tick_params(axis = 'y', labelsize = base_font - 3)
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlim(200, 12)

        if dx == 12.5:
            ax.axvspan(25, ax.get_xlim()[1], facecolor = "none", edgecolor = "0.75", hatch = "///", zorder = 0)

    ax3.legend(loc = "best", fontsize = base_font - 3, framealpha = 0.9)
    ax3.set_xlabel('Wavelength [km]', fontsize = base_font - 2)
    ax1.set_title("Power spectrum", fontsize = base_font, fontweight = "bold")

    return fig, ax1, ax2, ax3

if __name__ == "__main__":
    base_font = 16
    PATH_DATA_24 = f"{NOWWIND_INFERENCE}/predictions/19-23-37-89/arch_transformer_deep_HR_19-23-37-89_10082035/2024"
    PATH_DET = f"{NOWWIND_INFERENCE}/predictions/19-23-37-89/arch_transformer_deep_HR_Deterministic_19-23-37-89_10091557/2024"

    files = sorted(glob.glob(f"{PATH_DATA_24}/*/*/*.nc"))
    files_det = sorted(glob.glob(f"{PATH_DET}/*/*/*.nc"))

    channel_str = "23v"
    dx = 12.5

    try:
        with open(f"{PROJECT_ROOT}/Validation/PSD/psd_statistics/2024_{channel_str}.p", "rb") as fp:
            results = pickle.load(fp)

    except FileNotFoundError:
        results = compute_psd_statistics(files, files_det, channel_str, dx, "2024")

    
    colors = {"SSMIS": "C0", "AMSR2": "C1", "Diffusion": "C2", "Ens. mean": "C4", "Deterministic": "C3"}
    lower_wavelimit = 2 * dx
    upper_wavelimit = 250


    fig, ax = plt.subplots(figsize = (7, 7))

    for name, res in results.items():
        valid_data = np.where(np.logical_and(res["k_rad"] >= lower_wavelimit, res["k_rad"] <= upper_wavelimit))
        ax.loglog(res["k_rad"][valid_data], res["mean"][valid_data], color = colors[name], label = name)

        ax.fill_between(res["k_rad"][valid_data],
                        res["mean"][valid_data] - 1.96 * res["se"][valid_data],
                        res["mean"][valid_data] + 1.96 * res["se"][valid_data],
                        alpha = 0.25, color = colors[name])

    ax.legend(loc = "best", fontsize = base_font - 3, framealpha = 0.9)
    ax.set_ylabel('PSD', fontsize = base_font)
    ax.set_title('Power Spectral Density', fontsize = base_font, fontweight = "bold")
    ax.grid(True, which ='major', alpha = .3)
    ax.set_xlabel('Wavelength [km]', fontsize = base_font)
    ax.invert_xaxis()

    if dx == 6.25:
        ticks = [12.5, 25, 50, 100, 150, 200, 250]
    else:
        ticks = [25, 50, 100, 150, 200, 250]

    ax.set_xticks(ticks[:-1])
    ax.set_xticklabels([f"{t:.1f}" for t in ticks[:-1]], fontsize = base_font - 3)
    ax.tick_params(axis = 'y', labelsize = base_font - 3)
    ax.xaxis.set_minor_locator(mticker.NullLocator())

    fig.savefig(f"{PROJECT_ROOT}/Validation/PSD/figures/test-{channel_str}.png")

    # 2003
    PATH_DATA_03 = f"{NOWWIND_INFERENCE}/predictions/19-23-37-89/arch_transformer_deep_HR_19-23-37-89_10082035/2003"
    PATH_DET_03 = f"{NOWWIND_INFERENCE}/predictions/19-23-37-89/arch_transformer_deep_HR_Deterministic_19-23-37-89_10091557/2003"

    files_03 = sorted(glob.glob(f"{PATH_DATA_03}/*/*/*.nc"))
    files_det_03 = sorted(glob.glob(f"{PATH_DET}/*/*/*.nc"))

    try:
        with open(f"{PROJECT_ROOT}/Validation/PSD/psd_statistics/2003_{channel_str}.p", "rb") as fp:
            results_2003 = pickle.load(fp)

    except FileNotFoundError:
        results_2003 = compute_psd_statistics(files_03, files_det_03, channel_str, dx, "2003")

    fig, ax = plt.subplots(figsize = (7, 7))

    for name, res in results_2003.items():
        valid_data = np.where(np.logical_and(res["k_rad"] >= lower_wavelimit, res["k_rad"] <= upper_wavelimit))
        ax.loglog(res["k_rad"][valid_data], res["mean"][valid_data], color = colors[name], label = name)

        ax.fill_between(res["k_rad"][valid_data],
                        res["mean"][valid_data] - 1.96 * res["se"][valid_data],
                        res["mean"][valid_data] + 1.96 * res["se"][valid_data],
                        alpha = 0.25, color = colors[name])

    ax.legend(loc = "best", fontsize = base_font - 3, framealpha = 0.9)
    ax.set_ylabel('PSD', fontsize = base_font)
    ax.set_title('Power Spectral Density', fontsize = base_font, fontweight = "bold")
    ax.grid(True, which ='major', alpha = .3)
    ax.set_xlabel('Wavelength [km]', fontsize = base_font)
    ax.invert_xaxis()

    if dx == 6.25:
        ticks = [12.5, 25, 50, 100, 150, 200, 250]
    else:
        ticks = [25, 50, 100, 150, 200, 250]

    ax.set_xticks(ticks[:-1])
    ax.set_xticklabels([f"{t:.1f}" for t in ticks[:-1]], fontsize = base_font - 3)
    ax.tick_params(axis = 'y', labelsize = base_font - 3)
    ax.xaxis.set_minor_locator(mticker.NullLocator())

    fig.savefig(f"{PROJECT_ROOT}/Validation/PSD/figures/2003_test-{channel_str}.png")