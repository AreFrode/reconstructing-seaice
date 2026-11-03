import sys
import pathlib
import calendar

PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
import matplotlib.transforms as mtransforms

from datetime import date, datetime as dt, timedelta
from config.paths import NSIDC_RAW_DATA



def simple_data_timeline(fig, ax):
    TODAY = date.today()

    # ─── Platform definitions ─────────────────────────────────────────────────────
    PLATFORMS = [
        ("SSMIS", "SSM/I F08",    "ssmi-f8",   [date(1987, 7,  9)],  [date(1991, 12, 18)]),
        ("SSMIS", "SSM/I F11",    "ssmi-f11",  [date(1991, 12,  3)], [date(2000,  5, 16)]),
        ("SSMIS", "SSM/I F13",    "ssmi-f13",  [date(1995,  5,  3)], [date(2009, 11, 22)]),
        ("SSMIS", "SSMIS F17",    "ssmis-f17", [date(2006, 12, 14)], [TODAY]),
        ("SSMIS", "SSMIS F18",    "ssmis-f18", [date(2009, 10, 18)], [TODAY]),
        ("AMSR", "AMSR-E (Aqua)",   "amsr-aq",   [date(2002,  6,  1)], [date(2011, 10,  4)]),
        ("AMSR", "AMSR2 (GCOM-W1)", "amsr2-gw1", [date(2012,  7,  2)], [TODAY]),
        ("OURS", "OUR RECONSTRUCTION",       "amsr-like", [date(1992, 1, 1), date(2011, 10, 5)], [date(2002, 5, 31),date(2012, 7, 1)]),
    ]

    GROUP_COLORS = {
        "SSMIS": "#56B4E9",
        "AMSR": "#E69F00",
        # "OURS": "#bcbd22"
        "OURS": "#E69F00"
    }

    GROUP_HATCH = {
        "SSMIS": None,
        "AMSR": None,
        "OURS": "/",
    }


    def _dt(d: date) -> dt:
        return dt(d.year, d.month, d.day)
    # Global font scaling — change one number to scale everything
    BASE_FONT = 22
    plt.rcParams.update({
        "font.size":        BASE_FONT,
        "axes.titlesize":   BASE_FONT + 8,
        "axes.labelsize":   BASE_FONT,
        "xtick.labelsize":  BASE_FONT,
        "ytick.labelsize":  BASE_FONT,
        "legend.fontsize":  BASE_FONT - 2,
    })

    # Build row list with None separators between groups
    rows = []
    prev_group = None
    for group, label, disk_key, doc_start, doc_end in PLATFORMS:
        if prev_group is not None and group != prev_group:
            rows.append(None)
        rows.append({
            "group":     group,
            "label":     label,
            "doc_start": doc_start,
            "doc_end":   doc_end,
            "disk_key":  disk_key,
            "color":     GROUP_COLORS[group],
        })
        prev_group = group

    n = len(rows)

    fig.set_size_inches(24, n * 1.4 + 3)    
        
    # ── Draw platform bars ────────────────────────────────────────────────────
    bar_y_idx  = 0
    group_spans = {}
    disk_key_y = {}

    for row in rows:
        if row is None:
            bar_y_idx += 0
            continue
        
        if row['group'] == "OURS":
            bar_y_idx -= 1.5

        for lab_counter, (g_start, g_end) in enumerate(zip(row["doc_start"], row["doc_end"])):
            y     = bar_y_idx
            disk_key_y[row['disk_key']] = y
            color = row["color"]
            group = row["group"]
            start = _dt(g_start)
            end   = _dt(g_end)
            width = end - start          # timedelta — consistent with datetime left
            
            ax.barh(
                y,
                width,
                left=start,
                height=0.55,
                color=color,
                alpha=1.0,
                zorder=2,
                hatch=GROUP_HATCH[row["group"]]
            )

            # Label inside the bar, centred horizontally
            if lab_counter < 1:
                mid = start + width / 2
                ax.text(
                    mid, y, row["label"],
                    ha="center", va="center",
                    fontweight="bold",
                    color="white",
                    zorder=2,
                )

        bar_y_idx += 1

    # Line separating obs and recon
    ax.axvline(
        date(2002, 6, 1),
        color='k',
        linewidth=2.5,
        linestyle="--",
        alpha=1,
        zorder = 1
    )

    ax.xaxis_date()
    ax.set_xlim(left=_dt(date(1987, 6, 1)), right = _dt(TODAY + timedelta(days = 38)))   # ← SSM/I F08 start

    # ── Configure x-axis as dates (called ONCE, after all drawing) ───────────
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(axis="x", which="major", labelsize=22)
    ax.tick_params(axis="x", which="minor", labelsize=22)
    plt.xticks(rotation=35, ha="right")

    # ── y-axis: remove tick labels (text is inside bars now) ─────────────────
    ax.set_yticks([])
    ax.invert_yaxis()

    
    for group, (y_lo, y_hi) in group_spans.items():
        mid = (y_lo + y_hi) / 2
        ax.annotate(
            group,
            xy=(0, mid),
            xycoords=("axes fraction", "data"),
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right", va="center",
            color=GROUP_COLORS[group],
            fontweight="bold",
            rotation=90,
        )

    # ── Grid ──────────────────────────────────────────────────────────────────
    ax.grid(axis="x", which="major", linestyle="--", linewidth=1.4, alpha=0.45, zorder=0)
    ax.grid(axis="x", which="minor", linestyle=":",  linewidth=0.8, alpha=0.25, zorder=0)

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(color=GROUP_COLORS["SSMIS"], alpha=1., label="SSM/I - SSMIS\n(coarse resolution)\nInput data for reconstruction"),
        mpatches.Patch(color=GROUP_COLORS["AMSR"],            alpha=1., label="AMSR-E / AMSR2\n(high resolution)\nTarget data"),
        mpatches.Patch(facecolor=GROUP_COLORS["OURS"], hatch="//", hatchcolor = 'black', alpha = 1., label = "Reconstructed AMSR-like\nfrom downscaling diffusion model")
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize = BASE_FONT - 6, framealpha=0.9, borderpad = 1.0, labelspacing = 1.2, handlelength = 1.6)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    ax.set_xlabel("Year", fontweight = "bold", fontsize = BASE_FONT)
    ax.set_title(
        "Satellite observations and reconstructed record",
        fontweight="bold", pad=10,
    )

    plt.rcdefaults()

    return fig, ax


def visualize_data_timeline(fig, ax):
    TODAY = date.today()

    # ─── Platform definitions ─────────────────────────────────────────────────────
    PLATFORMS = [
        ("AVHRR", "AVHRR",             "avhrr",  date(1978, 10, 13), TODAY),
        ("SSMIS", "SSM/I F08",    "ssmi-f8",   date(1987, 7,  9),  date(1991, 12, 18)),
        ("SSMIS", "SSM/I F11",    "ssmi-f11",  date(1991, 12,  3), date(2000,  5, 16)),
        ("SSMIS", "SSM/I F13",    "ssmi-f13",  date(1995,  5,  3), date(2009, 11, 22)),
        ("SSMIS", "SSMIS F17",    "ssmis-f17", date(2006, 12, 14), TODAY),
        ("SSMIS", "SSMIS F18",    "ssmis-f18", date(2009, 10, 18), TODAY),
        ("AMSR", "AMSR-E (Aqua)",   "amsr-aq",   date(2002,  6,  1), date(2011, 10,  4)),
        ("AMSR", "AMSR2 (GCOM-W1)", "amsr2-gw1", date(2012,  7,  2), TODAY),
        ("MODIS", "MODIS (Terra/Aqua)", "modis", date(2002, 2, 24), TODAY),
    ]

    LEAD_PRODUCTS = [
        ("Fetterer et. al (1993)", "avhrr", date(1988, 1, 1), date(1992, 12, 31), "#1C1C1C", '--'),
        ("Lindsay & Rothrock (1995)", "avhrr", date(1989,1,1), date(1989,12,31), "#1C1C1C", '--'),
        ("Bröhan et.al (2014)", "amsr-aq", date(2002, 11, 1), date(2011, 4, 30)),
        ("Li et.al (2022)", "amsr2-gw1", date(2012, 11, 1), date(2020, 4, 30)),
        ("Ours",            "amsr-aq", date(1992, 1, 1), date(2002, 4, 30), "#d62728"),
        ("Hoffman et.al (2019)", "modis", date(2003, 1, 1), date(2018, 4, 30)),
        ("Reiser et.al (2020)", "modis", date(2002, 11, 3), date(2019, 4, 19)),
        ("Hoffman et.al (2022)", "modis", date(2002, 11, 1), date(2022, 4, 30)),
    ]

    GROUP_COLORS = {
        "SSMIS": "#1f77b4",
        "MODIS": "#8c564b",
        "AMSR": "#ff7f0e",
        "AVHRR": "#bcbd22"
    }

    # ─── Fold definitions (from CreateNSIDCSRZarrDataset.py) ─────────────────────
    FOLDS = {
        "train": {
            "ranges": [(date(2004, 1, 1), date(2011, 10, 4)),
                    (date(2012, 7, 2), date(2022, 12, 31))],
            "color": "#2ca02c",
            "alpha": 0.12,
        },
        "val": {
            "ranges": [(date(2023, 1, 1), date(2023, 12, 31))],
            "color": "#9467bd",
            "alpha": 0.20,
        },
        "test": {
            "ranges": [(date(2003, 1, 1), date(2003, 12, 31)),
                    (date(2024, 1, 1), date(2024, 12, 31))],
            "color": "#d62728",
            "alpha": 0.18,
        },
    }

    # Date ranges where paired AMSR+SSM/I data exists, from PrepareNSIDCData.WriteValidPaths()
    PAIRED_RANGES = {
        "ssmi-f13":   [(date(2003, 1,  1), date(2006, 12, 31))],
        "ssmis-f17":  [(date(2007, 1,  1), date(2011, 10, 31)),
                    (date(2012, 7,  1), date(2016, 12, 31))],
        "ssmis-f18":  [(date(2017, 1,  1), date(2024, 12, 31))],
        "amsr-aq":    [(date(2003, 1,  1), date(2011, 10, 31))],
        "amsr2-gw1":  [(date(2012, 7,  1), date(2024, 12, 31))],
        # F08 and F11 predate AMSR — no paired data
    }

    def _dt(d: date) -> dt:
        return dt(d.year, d.month, d.day)
    # Global font scaling — change one number to scale everything
    BASE_FONT = 22
    plt.rcParams.update({
        "font.size":        BASE_FONT,
        "axes.titlesize":   BASE_FONT + 8,
        "axes.labelsize":   BASE_FONT,
        "xtick.labelsize":  BASE_FONT,
        "ytick.labelsize":  BASE_FONT,
        "legend.fontsize":  BASE_FONT - 2,
    })

    # Build row list with None separators between groups
    rows = []
    prev_group = None
    for group, label, disk_key, doc_start, doc_end in PLATFORMS:
        if prev_group is not None and group != prev_group:
            rows.append(None)
        rows.append({
            "group":     group,
            "label":     label,
            "doc_start": doc_start,
            "doc_end":   doc_end,
            "disk_key":  disk_key,
            "color":     GROUP_COLORS[group],
        })
        prev_group = group

    n = len(rows)
    n_leads = len(LEAD_PRODUCTS)

    fig.set_size_inches(24, n * 1.4 + n_leads * 0.5 + 3)    

        # ── Draw fold spans FIRST, in pure date coordinates ──────────────────────
    # Use ax.axvspan with datetime objects. Do NOT call xaxis_date() yet —
    # axvspan will work with raw datetime objects before the axis is configured.
    for fold_name, fold in FOLDS.items():
        for r_start, r_end in fold["ranges"]:
            ax.axvspan(
                _dt(r_start), _dt(r_end),
                color=fold["color"],
                alpha=fold["alpha"],
                zorder=0,
            )
            # Vertical line at fold start
            ax.axvline(
                _dt(r_start),
                color=fold["color"],
                linewidth=2.5,
                linestyle="--",
                alpha=0.7,
                zorder=1,
            )
            # Date label at fold start
            '''
            ax.text(
                _dt(r_start), 0.99,
                f"  {r_start.strftime('%Y-%m-%d')}",
                transform=ax.get_xaxis_transform() + mtransforms.ScaledTranslation(4 / 72, 0, fig.dpi_scale_trans),
                ha="left", va="top",
                color=fold["color"],
                fontweight="bold",
                rotation=90,
                clip_on=True,
                zorder=3,
            )
            '''

    ax.axvline(_dt(FOLDS['test']['ranges'][-1][-1]),
               color=FOLDS['test']['color'],
               linewidth = 2.5,
               linestyle = '--',
               alpha=0.7,
               zorder=1,
    )
        
    # ── Draw platform bars ────────────────────────────────────────────────────
    bar_y_idx  = 0
    group_spans = {}
    group_y_positions = {}
    disk_key_y = {}

    for row in rows:
        if row is None:
            bar_y_idx += 0.6
            continue

        y     = bar_y_idx
        disk_key_y[row['disk_key']] = y
        color = row["color"]
        group = row["group"]
        start = _dt(row["doc_start"])
        end   = _dt(row["doc_end"])
        width = end - start          # timedelta — consistent with datetime left
            
        # Solid overlay for periods with actual paired AMSR+SSM/I data
        for p_start, p_end in PAIRED_RANGES.get(row["disk_key"], []):
            overlap_start = max(row["doc_start"], p_start)
            overlap_end   = min(row["doc_end"],   p_end)
            if overlap_start < overlap_end:
                ax.barh(
                    y,
                    _dt(overlap_end) - _dt(overlap_start),
                    left=_dt(overlap_start),
                    height=0.55,
                    color=color,
                    alpha=1.0,
                    zorder=2,
                )

        if group not in group_spans:
            group_spans[group] = [y, y]
        else:
            group_spans[group][1] = y

        group_y_positions.setdefault(group, []).append(y)
        ax.barh(y, width, left=start, height=0.55, color=color, alpha=0.75, zorder=1, hatch = '/')

        # Label inside the bar, centred horizontally
        mid = start + width / 2
        ax.text(
            mid, y, row["label"],
            ha="center", va="center",
            fontweight="bold",
            color="white",
            zorder=2,
        )

        bar_y_idx += 1

    ax.xaxis_date()
    ax.set_xlim(left=_dt(date(1987, 6, 1)), right = _dt(TODAY + timedelta(days = 38)))   # ← SSM/I F08 start

    x_left_num, x_right_num = ax.get_xlim()
    LEAD_COLOR = "#1C1C1C"
    LEAD_LS = "-"
    LEAD_Y_STEP = 0.28
    lead_disk_count = {}
    for entry in LEAD_PRODUCTS:
        lp_name, lp_disk_key, lp_start, lp_end = entry[:4]
        color = entry[4] if len(entry) > 4 else LEAD_COLOR
        linestyle = entry[5] if len(entry) > 5 else LEAD_LS

        if lp_disk_key not in disk_key_y:
            continue

        idx = lead_disk_count.get(lp_disk_key, 0)
        lead_disk_count[lp_disk_key] = idx + 1

        anchor_y = disk_key_y[lp_disk_key]
        y_lead = anchor_y + 0.42 + idx * LEAD_Y_STEP

        x0 = _dt(lp_start)
        x1 = _dt(lp_end)
        mid = x0 + .5 * (x1 - x0)

        # Clamp label anchor so centered text stays within axes
        pad = (x_right_num - x_left_num) * 0.09
        mid_num = mdates.date2num(mid)
        mid_num = max(x_left_num + pad, min(x_right_num - pad, mid_num))
        mid_clamped = mdates.num2date(mid_num)

        # Horixontal span line
        ax.hlines(y_lead, x0, x1, color = color, linewidth = 2.5, linestyles=linestyle, zorder = 3)
        ax.vlines([x0, x1], y_lead - 0.09, y_lead + 0.09, color = color, linewidth = 2.5, zorder = 3)
        ax.text(
            mid_clamped, y_lead + 0.22, lp_name,
            ha = "center", va = "bottom",
            color = color,
            fontsize = BASE_FONT - 4,
            fontweight = "bold",
            zorder = 4,
        )

    # ── Configure x-axis as dates (called ONCE, after all drawing) ───────────
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(axis="x", which="major", labelsize=22)
    ax.tick_params(axis="x", which="minor", labelsize=22)
    plt.xticks(rotation=35, ha="right")

    # ── y-axis: remove tick labels (text is inside bars now) ─────────────────
    ax.set_yticks([])
    ax.invert_yaxis()

    # ── Group annotations on left margin ─────────────────────────────────────
    for group, (y_lo, y_hi) in group_spans.items():
        mid = (y_lo + y_hi) / 2
        ax.annotate(
            group,
            xy=(0, mid),
            xycoords=("axes fraction", "data"),
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right", va="center",
            color=GROUP_COLORS[group],
            fontweight="bold",
            rotation=90,
        )

    # ── Grid ──────────────────────────────────────────────────────────────────
    ax.grid(axis="x", which="major", linestyle="--", linewidth=1.4, alpha=0.45, zorder=0)
    ax.grid(axis="x", which="minor", linestyle=":",  linewidth=0.8, alpha=0.25, zorder=0)

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(color="grey", hatch = '//', alpha=0.40, label="Documented availability"),
        mpatches.Patch(color="grey", alpha=1.0,  label="Used in model training/validation/test"),
        mpatches.Patch(color=GROUP_COLORS["AVHRR"],            alpha=0.75, label="AVHRR"),
        mpatches.Patch(color=GROUP_COLORS["SSMIS"], alpha=0.75, label="SSMI/S"),
        mpatches.Patch(color=GROUP_COLORS["AMSR"],            alpha=0.75, label="AMSR"),
        mpatches.Patch(color=GROUP_COLORS["MODIS"],            alpha=0.75, label="MODIS"),
        mpatches.Patch(color=FOLDS["train"]["color"], alpha=0.40, label="Train fold"),
        mpatches.Patch(color=FOLDS["val"]["color"],   alpha=0.50, label="Validation fold"),
        mpatches.Patch(color=FOLDS["test"]["color"],  alpha=0.50, label="Test fold"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", framealpha=0.85)

    ax.set_xlabel("Year")
    ax.set_title(
        "Satellite Platform and Lead climatology product Availability",
        fontweight="bold", pad=10,
    )

    return fig, ax



def main():
    figures_dir = f"{PROJECT_ROOT}/Visualization/figures"
    os.makedirs(figures_dir, exist_ok=True)


    # fig, ax = plt.subplots(figsize=(24, n * 1.4 + n_leads * 0.5 + 3))
    fig, ax = plt.subplots()

    fig, ax = visualize_data_timeline(fig, ax)

    fig.tight_layout()

    out = f"{figures_dir}/dataset_and_leadproduct_timeline.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")



if __name__ == "__main__":
    main()