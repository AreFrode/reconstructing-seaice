import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path().resolve().parent)
sys.path.insert(0, PROJECT_ROOT)

from config.paths import PATH_LEADS, NOWWIND_INFERENCE, NSIDC_HR_DATA_ROOT, NOWWIND_NSIDC_RAW_DATA
from SIC_Retrievals.nasateam import nasateam_sic

import netCDF4
import datetime
import glob
import xarray as xr
import numpy as np
import pandas as pd
import scipy as sp
import re
from collections import defaultdict
from tqdm import tqdm


from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.distributions.empirical_distribution import ECDF
from matplotlib import colormaps, transforms as mtransforms
from matplotlib import pyplot as plt, lines as mlines

MM = 1 / 25.4  # Nature: 89 mm (1 column) or 183 mm (2 columns) wide, max 247 mm tall
FIG_DIR = f"{PROJECT_ROOT}/LeadAnalysis/figures"

NATURE_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "0.88",
    "grid.linewidth": 0.4,
    "axes.axisbelow": True,
    "lines.linewidth": 1.0,
    "legend.frameon": False,
    "pdf.fonttype": 42,  # keep text editable in Illustrator
    "ps.fonttype": 42,
    "savefig.dpi": 600,
}

# Okabe-Ito colour-blind safe palette
MODEL_COLORS = {"amsr": "#E69F00", "sr": "#CC79A9", "ens": "#009E73", "det": "#D55E00"}
MODEL_LABELS = {"amsr": "AMSR", "sr": "Diffusion", "ens": "Ens. mean", "det": "Deterministic"}

def _panel_label(ax, letter):
    offset = mtransforms.ScaledTranslation(-16 / 72, 4 / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, letter, transform = ax.transAxes + offset, fontsize = 8,
            fontweight = "bold", va = "bottom", ha = "left")


def _year_label(ax, year, x = 0.04, y = 0.96, ha = "left", va = "top"):
    ax.text(x, y, str(year), transform = ax.transAxes, ha = ha, va = va,
            fontsize = 7, fontweight = "bold")

def _read_metric(path, var):
    with netCDF4.Dataset(path, "r") as nc:
        return np.ma.filled(nc.variables[var][:, 0].astype(float), np.nan)

def _save_figure(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG_DIR}/{name}.{ext}", bbox_inches = "tight", pad_inches = 0.02)

def _result_stores():
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    det_weights = "arch_transformer_deep_HR_Deterministic_19-23-37-89_10091557"
    return {
        "amsr": [f"{PATH_LEADS}/results/{weights}/amsr/{y}_lead_metrics.nc" for y in (2003, 2024)],
        "sr": [f"{PATH_LEADS}/results/{weights}/sr/{y}_0_lead_metrics.nc" for y in (2003, 2024)],
        "ens": [f"{PATH_LEADS}/results/{weights}/ensmean/{y}_0_lead_metrics.nc" for y in (2003, 2024)],
        "det": [f"{PATH_LEADS}/results/{det_weights}/det/{y}_0_lead_metrics.nc" for y in (2003, 2024)],
    }

def add_sensor_markings(ax):
    f11 = datetime.date.fromisoformat('1992-01-01')
    ax.axvline(f11, ls = '--', color = 'gray')
    ax.text(f11, 1.05, "SSMI-F11", rotation=0, 
        verticalalignment='center', horizontalalignment='center',
        transform=ax.get_xaxis_transform())

    f13 = datetime.date.fromisoformat('1995-06-01')
    ax.axvline(f13, ls = '--', color = 'gray')
    ax.text(f13, 1.05, "SSMI-F13", rotation=0, 
        verticalalignment='center', horizontalalignment='center',
        transform=ax.get_xaxis_transform())

    f17 = datetime.date.fromisoformat('2007-01-01')
    ax.axvline(f17, ls = '--', color = 'gray')
    ax.text(f17, 1.05, "SSMIS-F17", rotation=0, 
        verticalalignment='center', horizontalalignment='center',
        transform=ax.get_xaxis_transform())

    f18 = datetime.date.fromisoformat('2017-01-01')
    ax.axvline(f18, ls = '--', color = 'gray')
    ax.text(f18, 1.05, "SSMIS-F18", rotation=0, 
        verticalalignment='center', horizontalalignment='center',
        transform=ax.get_xaxis_transform())

    amsre = datetime.date.fromisoformat('2003-01-01')
    ax.axvline(amsre, ls = '--', color = 'C3', zorder = 1)
    ax.text(amsre, 1.05, "AMSR-E", rotation=0, 
        verticalalignment='center', horizontalalignment='center',
        transform=ax.get_xaxis_transform())

    
    amsr2 = datetime.date.fromisoformat('2012-07-02')
    ax.axvline(amsr2, ls = '--', color = 'green')
    ax.text(amsr2, 1.05, "AMSR2", rotation=0, 
        verticalalignment='center', horizontalalignment='center',
        transform=ax.get_xaxis_transform())

def plot_cdf(fig, ax, amsr, sr, ens, det, var = "mean_width_km"):
    stores = {"amsr": amsr, "sr": sr, "ens": ens, "det": det}
    # AMSR is the reference: thicker, drawn underneath
    for key, lw, z in [("amsr", 1.6, 2), ("sr", 0.9, 3), ("ens", 0.9, 3), ("det", 0.9, 3)]:
        values = _read_metric(stores[key], var)
        e = ECDF(values[np.isfinite(values)])
        ax.step(e.x, e.y, where = "post", color = MODEL_COLORS[key], lw = lw, zorder = z,
                label = MODEL_LABELS[key])

    amsr = _read_metric(stores["amsr"], var)
    diff = _read_metric(stores["sr"], var)
    det = _read_metric(stores["det"], var)

    print(f"{np.mean(amsr)=}")
    print(f"{np.mean(diff)=}")
    print(f"{np.mean(det)=}")
    
    ax.set_ylim(0, 1.02)
    return fig, ax

def plot_boxes(fig, ax, amsr, sr, ens, det, var = "n_leads"):
    keys = ["amsr", "sr", "ens", "det"]
    data = []
    for path in (amsr, sr, ens, det):
        v = _read_metric(path, var)
        data.append(v[np.isfinite(v)])
        print(np.mean(v[np.isfinite(v)]))

    bp = ax.boxplot(data, widths = 0.6, showfliers = False, patch_artist = True,
                    boxprops = {"linewidth": 0.5}, whiskerprops = {"linewidth": 0.5},
                    capprops = {"linewidth": 0.5}, medianprops = {"color": "k", "linewidth": 1.0})
    for box, key in zip(bp["boxes"], keys):
        box.set_facecolor(MODEL_COLORS[key])

    ax.set_xticks(range(1, 5))
    ax.set_xticklabels([MODEL_LABELS[k] for k in keys], rotation = 45, ha = "right", rotation_mode = "anchor")
    ax.set_ylabel("Leads per day")
    ax.grid(axis = "x", visible = False)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.05)

    return fig, ax

def lead_width_analysis():
    stores = _result_stores()

    with plt.rc_context(NATURE_RC):
        fig, ax = plt.subplots(2, 3, figsize = (183 * MM, 120 * MM), layout = "constrained")

        for row, year in enumerate((2003, 2024)):
            s = [stores[k][row] for k in ("amsr", "sr", "ens", "det")]
            plot_cdf(fig, ax[row, 0], *s, "mean_width_km")
            plot_cdf(fig, ax[row, 1], *s, "total_length_km")
            plot_boxes(fig, ax[row, 2], *s)

            ax[row, 0].set_ylabel("Cumulative probability")
            ax[row, 1].tick_params(labelleft = False)
            ax[row, 0].set_xlabel("Daily mean lead width (km)")
            ax[row, 1].set_xlabel("Daily total lead length (km)")
            _year_label(ax[row, 0], year)

        ax[0, 0].legend(loc = "lower right")
        ax[0, 0].set_title("Lead width")
        ax[0, 1].set_title("Lead length")
        ax[0, 2].set_title("Leads per day")

        for a, letter in zip(ax.flat, "abcdef"):
            _panel_label(a, letter)

        _save_figure(fig, "Lead_statistics")

def _lead_fraction_limits(stores):
    vals = np.concatenate([_read_metric(p, "lead_fraction") for paths in stores.values() for p in paths])
    vals = vals[np.isfinite(vals)]
    lo, hi = vals.min(), vals.max()
    pad = 0.05 * (hi - lo)
    return (lo - pad, hi + pad)
 
def plot_scatter(fig, axes, amsr, sr, ensmean, det, lims):
    obs = _read_metric(amsr, "lead_fraction")

    for ax, key, path in zip(axes, ("sr", "ens", "det"), (sr, ensmean, det)):
        pred = _read_metric(path, "lead_fraction")
        ok = np.isfinite(obs) & np.isfinite(pred)
        x, y = obs[ok], pred[ok]

        print(np.mean(y/ x))

        ax.scatter(x, y, s = 4, color = MODEL_COLORS[key], alpha = 0.5, linewidths = 0, rasterized = True)
        ax.plot(lims, lims, color = "0.25", lw = 0.6, ls = "--", zorder = 1)  # 1:1 line
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal")

    return fig, axes


def leads_scatter():
    stores = _result_stores()
    lims = _lead_fraction_limits(stores)
    titles = ["Diffusion (single member)", "Diffusion (ensemble mean)", "Deterministic"]

    with plt.rc_context(NATURE_RC):
        fig, ax = plt.subplots(2, 3, figsize = (183 * MM, 125 * MM), sharex = True, sharey = True,
                               layout = "constrained")

        for row, year in enumerate((2003, 2024)):
            plot_scatter(fig, ax[row], stores["amsr"][row], stores["sr"][row],
                         stores["ens"][row], stores["det"][row], lims)


            for a in ax[row]:
                _year_label(a, year, x = 0.04, y = 0.96, ha = "left", va = "top")
                break

        for a, t in zip(ax[0], titles):
            a.set_title(t)
        for a in ax[1]:
            a.set_xlabel("AMSR daily lead fraction")
        for a in ax[:, 0]:
            a.set_ylabel("Predicted daily lead fraction")
        for a, letter in zip(ax.flat, "abcdef"):
            _panel_label(a, letter)

        _save_figure(fig, "scatter_leads")

def lead_reconsturction_timeline(fig, ax, base_font = 16):
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    amsr_stores = sorted([file_path for file_path in pathlib.Path(f"{PATH_LEADS}/results/{weights}/amsr").glob('**/*.nc') if re.match(r"[0-9]+_.*\.nc", str(file_path.name))])

    amsr_metrics = xr.open_mfdataset(amsr_stores, combine = 'by_coords', data_vars = 'all')

    amsr_mm = amsr_metrics.resample(time='1ME').mean()

    sr_stores = sorted([file_path for file_path in pathlib.Path(f"{PATH_LEADS}/results/{weights}/sr").glob('**/*.nc') if re.match(r"[0-9]+_.*\.nc", str(file_path.name))])

    sr_metrics = xr.open_mfdataset(sr_stores, combine = 'by_coords', data_vars = 'all')

    sr_mm = sr_metrics.resample(time='1ME').mean()

    ax.plot(amsr_mm.time, amsr_mm["lead_fraction"][:, 0], label = 'AMSR', color = "#E69F00", zorder = 2)
    ax.plot(sr_mm.time, sr_mm["lead_fraction"][:, 0], label = 'Diffusion', alpha = 0.7, color = "#CC79A7", zorder = 3)
    # ax['A'].fill_between(sr_store.time, sr_store[variable].mean(dim='member')[:, 0] - sr_store[variable].std(dim="member")[:, 0], sr_store[variable].mean(dim='member')[:, 0] + sr_store[variable].std(dim="member")[:, 0], alpha=0.3, label = "1 std")

    ax.axvline(datetime.date.fromisoformat("2004-01-01"), ls = "--", color = "C3", zorder = 1)
    ax.axvspan(xmin = datetime.date.fromisoformat("2003-01-01"), xmax = datetime.date.fromisoformat("2004-01-01"), color = "C3", alpha = .2, zorder = 0)

    ax.text(datetime.date.fromisoformat("2004-02-01"), 0.95, "r = 0.94", fontsize = base_font - 4, color = "C3", transform = ax.get_xaxis_transform())

    # Add vertical lines for test-folds
    ax.axvline(datetime.date.fromisoformat("2024-01-01"), ls = "--", color = "C4", zorder = 1) 
    ax.axvline(datetime.date.fromisoformat("2025-01-01"), ls = "--", color = "C4", zorder = 1)
    ax.axvspan(xmin = datetime.date.fromisoformat("2024-01-01"), xmax = datetime.date.fromisoformat("2025-01-01"), color = "C4", alpha = .2, zorder = 0)

    ax.text(datetime.date.fromisoformat("2023-12-01"), 0.95, "r = 0.91", fontsize = base_font - 4, color = "C4", transform = ax.get_xaxis_transform(), horizontalalignment = "right")

    ax.set_ylabel("Lead fraction", fontsize = base_font - 2)
    ax.set_xlabel("Year", fontsize = base_font - 2)
    ax.set_title('Arctic Ocean', loc = 'right', fontsize = base_font - 4)
    ax.grid(True, alpha = 0.3)
    add_sensor_markings(ax)

    ax.legend()

    return fig, ax


# def sie_reconstruction_timeline(fig, ax, base_font = 16):



if __name__ == "__main__":
    leads_scatter()
    lead_width_analysis()