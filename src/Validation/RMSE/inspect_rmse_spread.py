import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path().resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import re
import os
import glob
import netCDF4
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import patches as mpatches
from matplotlib import lines as mlines
from datetime import datetime
from tqdm import tqdm

from config.paths import PATH_INFERENCE, PATH_VALIDATION, NOWWIND_INFERENCE, NOWWIND_NSIDC_RAW_DATA

from Validation.RMSE.inspect_abserr import RSE
from Validation.RMSE.bulk_rmse import scale_factor_map

def plot_as_lines(std_flat, err_flat, ens_flat):
    quantiles = np.percentile(ens_flat, np.arange(0, 100 + 25, 25))

    vmax = np.percentile(std_flat[np.isfinite(std_flat)], 99)
    vmax_err = np.percentile(err_flat[np.isfinite(err_flat)], 99)

    n_bins = 30
    # bins = np.quantile(std_flat, np.linspace(0, 1, n_bins + 1))
    # bins = np.unique(bins)
    bins = np.linspace(0, vmax, n_bins + 1)

    bin_centers, counts = [], []
    medians = {'25': [], '50': [], '75': [], '100': []}
    p25 = {'25': [], '50': [], '75': [], '100': []}
    p75 = {'25': [], '50': [], '75': [], '100': []}

    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (std_flat >= lo) & (std_flat < hi)
        vals = err_flat[mask]
        ens_vals = ens_flat[mask]

        counts.append(len(vals))
        print(f"Bin {i:2d}: [{lo:.2f}, {hi:.2f}] — {len(vals)} points")

        bin_centers.append((lo + hi) / 2)

        for i, quantile in enumerate(['25', '50', '75', '100']):
            stratify_mask = (ens_vals >= quantiles[i]) & (ens_vals < quantiles[i+1])

            medians[quantile].append(np.median(vals[stratify_mask]))
            p25[quantile].append(np.percentile(vals[stratify_mask], 25))
            p75[quantile].append(np.percentile(vals[stratify_mask], 75))

    bin_centers = np.array(bin_centers)
    # medians = np.array(medians)
    # p25 = np.array(p25)
    # p75 = np.array(p75)

    fig, ax = plt.subplots(1, 1, figsize = (5, 6))

    handles = []
    for i, quantile in enumerate(['25', '50', '75', '100']):
        line, = ax.plot(bin_centers, medians[quantile], lw=2, ms=5, label=f'median RMSE [{quantiles[i]:.1f} - {quantiles[i+1]:.1f})')
        handles.append(line)
        ax.fill_between(bin_centers, p25[quantile], p75[quantile], alpha=0.25)

    line, = ax.plot([0, vmax], [0, vmax], 'k--', lw=1.5, label='perfect model')
    handles.append(line)
    ax.set_xlim(0, vmax)
    ax.set_ylim(0, vmax_err)
    ax.set_aspect('equal')
    ax.set_xlabel('Ensemble spread (std)')
    ax.set_ylabel('Ensemble RMSE')
    ax.set_title('Binned Spread-skill')
    
    gray_patch = mpatches.Patch(color='gray', alpha=0.25, label='IQR')
    handles.append(gray_patch)
    ax.legend(handles = handles, fontsize=8)

    fig.tight_layout()

    fig.savefig(f"{PATH_VALIDATION}/RMSE/figures/skill-spread.png", bbox_inches = 'tight')

def plot_as_line(std_flat, err_flat):
    vmax = np.percentile(std_flat[np.isfinite(std_flat)], 99)
    vmax_err = np.percentile(err_flat[np.isfinite(err_flat)], 99)

    n_bins = 30
    # bins = np.quantile(std_flat, np.linspace(0, 1, n_bins + 1))
    # bins = np.unique(bins)
    bins = np.linspace(0, vmax, n_bins + 1)

    bin_centers, counts = [], []
    medians = []
    p25 = []
    p75 = []

    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (std_flat >= lo) & (std_flat < hi)
        vals = err_flat[mask]

        counts.append(len(vals))
        print(f"Bin {i:2d}: [{lo:.2f}, {hi:.2f}] — {len(vals)} points")

        bin_centers.append((lo + hi) / 2)

        medians.append(np.median(vals))
        p25.append(np.percentile(vals, 25))
        p75.append(np.percentile(vals, 75))

    bin_centers = np.array(bin_centers)
    # medians = np.array(medians)
    # p25 = np.array(p25)
    # p75 = np.array(p75)

    fig, ax = plt.subplots(1, 1, figsize = (5, 9))

    handles = []
    line, = ax.plot(bin_centers, medians, lw=2, ms=5, label=f'median RMSE')
    handles.append(line)
    ax.fill_between(bin_centers, p25, p75, alpha=0.25)

    line, = ax.plot([0, vmax], [0, vmax], 'k--', lw=1.5, label='perfect model')
    handles.append(line)
    ax.set_xlim(0, vmax)
    ax.set_ylim(0, 12)
    ax.set_aspect('equal')
    ax.set_xlabel('Ensemble spread (std)')
    ax.set_ylabel('Ensemble RMSE')
    ax.set_title('Binned Spread-skill')
    
    gray_patch = mpatches.Patch(color='C0', alpha=0.25, label='IQR')
    handles.append(gray_patch)
    ax.legend(handles = handles, fontsize=8)

    fig.tight_layout()

    fig.savefig(f"{PATH_VALIDATION}/RMSE/figures/skill-spread_line.png", bbox_inches = 'tight')

def plot_channels_lines(stds_flat, errs_flat):
    vmax = np.percentile(stds_flat[:3][np.isfinite(stds_flat[:3])], 99)
    vmax_err = np.percentile(errs_flat[:3][np.isfinite(errs_flat[:3])], 99)

    vmax_sic = np.percentile(stds_flat[-1][np.isfinite(stds_flat[-1])], 99)
    vmax_err_sic = np.percentile(errs_flat[-1][np.isfinite(errs_flat[-1])], 99)

    n_bins = 30
    # bins = np.quantile(std_flat, np.linspace(0, 1, n_bins + 1))
    # bins = np.unique(bins)
    bins = np.linspace(0, vmax, n_bins + 1)

    bins_sic = np.linspace(0, vmax_sic, n_bins + 1)

    bin_centers = []
    bin_centers_sic = []
    counts = {'19': [], '37': [], '89': [], 'sic': []}
    medians = {'19': [], '37': [], '89': [], 'sic': []}
    p25 = {'19': [], '37': [], '89': [], 'sic': []}
    p75 = {'19': [], '37': [], '89': [], 'sic': []}

    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        bin_centers.append((lo + hi) / 2)
        for channel, std_flat, err_flat in zip(['19', '37', '89'], stds_flat, errs_flat):
            mask = (std_flat >= lo) & (std_flat < hi)
            vals = err_flat[mask]

            counts[channel].append(len(vals))
            print(f"Bin {i:2d}: [{lo:.2f}, {hi:.2f}] — {len(vals)} points")


            medians[channel].append(np.median(vals))
            p25[channel].append(np.percentile(vals, 25))
            p75[channel].append(np.percentile(vals, 75))

    for i, (lo, hi) in enumerate(zip(bins_sic[:-1], bins_sic[1:])):
        bin_centers_sic.append((lo + hi) / 2)
        mask = (stds_flat[-1] >= lo) & (stds_flat[-1] < hi)
        vals = errs_flat[-1][mask]

        counts['sic'].append(len(vals))
        print(f"Bin {i:2d}: [{lo:.2f}, {hi:.2f}] — {len(vals)} points")


        medians['sic'].append(np.median(vals))
        p25['sic'].append(np.percentile(vals, 25))
        p75['sic'].append(np.percentile(vals, 75))

    bin_centers = np.array(bin_centers)
    bin_centers_sic = np.array(bin_centers_sic)
    # medians = np.array(medians)
    # p25 = np.array(p25)
    # p75 = np.array(p75)

    # Slope of median spread-skill line (binned OLS)
    for channel, centers in [('19', bin_centers), ('37', bin_centers), ('89', bin_centers), ('sic', bin_centers_sic)]:
        med = np.array(medians[channel])
        valid = np.isfinite(med)
        if valid.sum() < 2:
            print(f"[{channel}] not enough valid bins")
            continue
        A = np.vstack([centers[valid], np.ones(valid.sum())]).T
        m, b = np.linalg.lstsq(A, med[valid], rcond=None)[0]
        print(f"[{channel}] spread-skill slope: {m:.4f}  intercept: {b:.4f}")

    fig, ax = plt.subplots(1, 2, figsize = (7, 8))

    handles = []

    colors = {'19': '#185FA5',
              '37': '#D85A30',
              '89': '#1D9E75',
              'sic': '#BA7517'}

    for i, channel in enumerate(['19', '37', '89']):
        line, = ax[0].plot(bin_centers, medians[channel], lw=2, ms=5, label=f'median RMSE [{channel}v]', c = colors[channel])
        handles.append(line)
        ax[0].fill_between(bin_centers, p25[channel], p75[channel], alpha=0.25, color = colors[channel])

    line, = ax[1].plot(bin_centers_sic, medians['sic'], lw=2, ms=5, label = 'median RMSE [sic]', c = colors['sic'])
    handles.append(line)
    ax[1].fill_between(bin_centers_sic, p25['sic'], p75['sic'], alpha = 0.25, color = colors['sic'])

    line, = ax[0].plot([0, vmax], [0, vmax], 'k--', lw=1.5, label='perfect model')
    ax[1].plot([0, vmax], [0, vmax], 'k--', lw=1.5)

    handles.append(line)
    ax[0].set_xlim(0, vmax)
    ax[0].set_ylim(0, vmax_err)
    ax[0].set_box_aspect(1)
    ax[0].set_xlabel('Ensemble spread (std)')
    ax[0].grid(True)

    ax[1].set_xlim(0, vmax_sic)
    ax[1].set_ylim(0, vmax_err_sic)
    ax[1].set_box_aspect(1)
    ax[1].set_xlabel('Ensemble spread (std)')
    ax[1].grid(True)

    ax[0].set_ylabel('Ensemble RMSE')
    ax[0].set_title('Spread-skill Tb')
    ax[1].set_title('Spread-skill sic')
    
    gray_patch = mpatches.Patch(color='gray', alpha=0.25, label='IQR')
    handles.append(gray_patch)
    ax[0].legend(handles = handles, fontsize=8)

    fig.tight_layout()

    print("Saving figure...")
    fig.savefig(f"{PATH_VALIDATION}/RMSE/figures/skill-spread_tbsic.pdf", bbox_inches = 'tight', dpi = 150)

def main():  
    PATH_DATA = f"{PATH_INFERENCE}/predictions/19-37-89/arch_transformer_deep_19-37-89_25050017"

    if not os.path.exists(f"{PROJECT_ROOT}/Validation/RMSE/std_flat.npy"):
        files = sorted(glob.glob(f"{PATH_DATA}/2024/**/**/*.nc"))
    
        datetimes = []
        for file in files:
            match = re.search(r'(\d{10})\.nc$', file)
            dt = datetime.strptime(match.group(1), "%Y%m%d%H")
            datetimes.append(dt)

        rmse_ens = np.zeros((4, len(datetimes), 896, 608))
        std_ens = np.zeros_like(rmse_ens)
        # ens_mean = np.zeros_like(rmse_ens)


        for i, file in enumerate(tqdm(files)):
            with netCDF4.Dataset(file, "r") as nc:
                amsr_19 = nc['amsr_tb19v'][:]
                sr_19   = nc['sr_tb19v'][:]
                ens_19  = nc['ensemble_mean_tb19v'][:]
                amsr_37 = nc['amsr_tb37v'][:]
                sr_37   = nc['sr_tb37v'][:]
                ens_37  = nc['ensemble_mean_tb37v'][:]
                amsr_89 = nc['amsr_tb89v'][:]
                sr_89   = nc['sr_tb89v'][:]
                ens_89  = nc['ensemble_mean_tb89v'][:]
                amsr_sic = nc['amsr_sic'][:]
                sr_sic   = nc['sr_sic'][:]
                ens_sic  = nc['ensemble_mean_sic'][:]

            std_ens[0, i] = np.std(sr_19, axis = 0)
            rmse_ens[0, i] = RSE(ens_19, amsr_19)
            std_ens[1, i] = np.std(sr_37, axis = 0)
            rmse_ens[1, i] = RSE(ens_37, amsr_37)
            std_ens[2, i] = np.std(sr_89, axis = 0)
            rmse_ens[2, i] = RSE(ens_89, amsr_89)
            std_ens[3, i] = np.std(sr_sic, axis = 0)
            rmse_ens[3, i] = RSE(ens_sic, amsr_sic)

        std_flat = std_ens.reshape(4, -1)
        err_flat = rmse_ens.reshape(4, -1)

        np.save(f"{PROJECT_ROOT}/Validation/RMSE/std_flat.npy", std_flat)
        np.save(f"{PROJECT_ROOT}/Validation/RMSE/err_flat.npy", err_flat)

    else:
        std_flat = np.load(f"{PROJECT_ROOT}/Validation/RMSE/std_flat.npy")
        err_flat = np.load(f"{PROJECT_ROOT}/Validation/RMSE/err_flat.npy")

    plot_channels_lines(std_flat, err_flat)
    


def rmse_spread_skill(fig, ax, year, base_font = 16):
    PATH_DATA = f"{NOWWIND_INFERENCE}/predictions/19-23-37-89/arch_transformer_deep_HR_19-23-37-89_10082035/{year}"

    if year == 2024:
        amsr_path = f"{NOWWIND_NSIDC_RAW_DATA}/amsr2-gw1"
        amsr_str = "2"

    else:
        amsr_path = f"{NOWWIND_NSIDC_RAW_DATA}/amsr-aq"
        amsr_str = "E"

    if not os.path.exists(f"{PROJECT_ROOT}/Validation/RMSE/{year}_193789_std_flat.npy"):
        files = sorted(glob.glob(f"{PATH_DATA}/*/*/*.nc"))

        datetimes = []

        for file in files:
            match = re.search(r'(\d{10})\.nc$', file)
            dt = datetime.strptime(match.group(1), "%Y%m%d%H")
            datetimes.append(dt)

        rmse_ens = np.zeros((3, len(datetimes), 896 * 608))
        std_ens = np.zeros_like(rmse_ens)

        for i, file in enumerate(tqdm(files)):
            yyyymmdd = file[-13:-5]
            with netCDF4.Dataset(file, "r") as nc:
                sr19v = nc['sr_tb19v'][:]
                sr37v = nc['sr_tb37v'][:]
                sr89v = nc['sr_tb89v'][:]

            with netCDF4.Dataset(f"{amsr_path}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/AMSR_U{amsr_str}_L3_SeaIce12km_B04_{yyyymmdd}.nc", "r") as nc:
                amsr19v = np.ma.filled(nc.variables['tb19v'][0], np.nan)
                amsr37v = np.ma.filled(nc.variables['tb37v'][0], np.nan)

            with netCDF4.Dataset(f"{amsr_path}/{yyyymmdd[:4]}/{yyyymmdd[4:6]}/AMSR_U{amsr_str}_L3_SeaIce6km_B04_{yyyymmdd}.nc", "r") as nc:
                amsr89v = nc.variables['tb89v'][0]


            var19 = sr19v.var(axis = 0).ravel()
            sq19 = ((sr19v.mean(axis = 0) - amsr19v)**2).ravel()

            var37 = sr37v.var(axis = 0).ravel()
            sq37 = ((sr37v.mean(axis = 0) - amsr37v)**2).ravel()

            var89 = sr89v.var(axis = 0).ravel()[::4]
            sq89 = ((sr89v.mean(axis = 0) - amsr89v)**2).ravel()[::4]

            std_ens[0, i] = var19
            rmse_ens[0, i] = sq19

            std_ens[1, i] = var37
            rmse_ens[1, i] = sq37

            std_ens[2, i] = var89
            rmse_ens[2, i] = sq89

        np.save(f"{PROJECT_ROOT}/Validation/RMSE/{year}_193789_std_flat.npy", std_ens)
        np.save(f"{PROJECT_ROOT}/Validation/RMSE/{year}_193789_err_flat.npy", rmse_ens)

    else:
        std_ens = np.load(f"{PROJECT_ROOT}/Validation/RMSE/{year}_193789_std_flat.npy")
        rmse_ens = np.load(f"{PROJECT_ROOT}/Validation/RMSE/{year}_193789_err_flat.npy")

    rmse_ens[rmse_ens == 1e20] = np.nan

    vmax = np.percentile(std_ens[np.isfinite(std_ens)], 99)
    vmax_err = np.percentile(rmse_ens[np.isfinite(rmse_ens)], 99)

    n_bins = 30
    # bins = np.quantile(std_flat, np.linspace(0, 1, n_bins + 1))
    # bins = np.unique(bins)
    bins = np.linspace(0, vmax, n_bins + 1)

    bin_centers = []
    counts = {'19': [], '37': [], '89': []}
    spread = {'19': [], '37': [], '89': []}
    skill = {'19': [], '37': [], '89': []}
    p25 = {'19': [], '37': []} #, '89': [], 'sic': []}
    p75 = {'19': [], '37': []} #, '89': [], 'sic': []}

    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        bin_centers.append((lo + hi) / 2)
        for channel, std_flat, err_flat in zip(['19', '37', '89'], std_ens, rmse_ens):
            mask = (std_flat >= lo) & (std_flat < hi)
            vals = err_flat[mask]

            counts[channel].append(len(np.isfinite(vals)))
            print(f"Bin {i:2d}: [{lo:.2f}, {hi:.2f}] — {len(vals)} points")


            spread[channel].append(np.sqrt(np.mean(std_flat[mask])))
            skill[channel].append(np.sqrt(np.nanmean(vals)))

    bin_centers = np.array(bin_centers)
    # medians = np.array(medians)
    # p25 = np.array(p25)
    # p75 = np.array(p75)

    handles = []

    colors = {'19': '#185FA5',
              '37': '#D85A30',
              '89': '#1D9E75'}

    for i, channel in enumerate(['19', '37', '89']):
        line, = ax.plot(spread[channel], skill[channel], lw=2, ms=5, label=f'{channel}v', c = colors[channel])
        handles.append(line)
        # ax.fill_between(bin_centers, p25[channel], p75[channel], alpha=0.25, color = colors[channel])

    lim = max(np.nanmax(spread['19'] + spread['37'] + spread['89']), np.nanmax(skill['19'] + skill['37'] + skill['89']))
    line_pm, = ax.plot([0, lim], [0, lim], 'k--', lw=1.5, label='Perfect model')

    handles.append(line_pm)
    # ax.set_xlim(0, vmax)
    # ax.set_ylim(0, vmax_err)
    ax.set_box_aspect(1)
    ax.set_xlabel('Ensemble spread (std)', fontsize = base_font - 2)
    ax.grid(True)

    ax.set_ylabel('Ensemble RMSE', fontsize = base_font - 2)
    ax.set_title(f'Spread-skill {year}', fontsize = base_font, fontweight = "bold")
    
    ax.legend(handles = handles, fontsize=base_font - 4)

    return fig, ax 


if __name__ == "__main__":

    main()