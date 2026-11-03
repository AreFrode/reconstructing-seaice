import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

import pickle
import glob
import netCDF4
import statsmodels.formula.api as smf

import numpy as np
import pandas as pd

from matplotlib import dates as mdates
from tqdm import tqdm
from config.paths import NOWWIND_ROOT, NOWWIND_INFERENCE
from LeadAnalysis.LeadFrequency import get_data
from LeadAnalysis.LeadFrequency_difference import get_subregion_mask
from LeadAnalysis.LeadGeometry import post_process_tic



def visualize_statistics_subregion(fig, ax1, ax2, base_font = 16):
    weights = "arch_transformer_deep_HR_19-23-37-89_10082035"
    mode = weights[-20:-9]

    PATH_DATA = f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}"

    with netCDF4.Dataset(sorted(glob.glob(f"{NOWWIND_INFERENCE}/predictions/{mode}/{weights}/2003/*/*/*.nc"))[0], "r") as nc:
        lat = nc["lat_hr"][:]
        lon = nc["lon_hr"][:]


    elat0, elat1, elon0, elon1 = 76, 81, -150, -125
    mask1 = get_subregion_mask(lat, lon, lat_min = elat0, lat_max = elat1, lon_min = elon0, lon_max = elon1)
    
    plat0, plat1, plon0, plon1 = 71, 75, -164, -152
    mask2 = get_subregion_mask(lat, lon, lat_min = plat0, lat_max = plat1, lon_min = plon0, lon_max = plon1)

    files_december = get_data(PATH_DATA, "sr", exclude_months={"01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11"})

    try:
        with open(f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}/arrays/december_counts_s1.p", "rb") as fp:
            sdomain1 = pickle.load(fp)

        with open(f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}/arrays/december_counts_s2.p", "rb") as fp:
            sdomain2 = pickle.load(fp)

    except FileNotFoundError:
        sdomain1 = {}
        sdomain2 = {}
        for file in tqdm(files_december):
            yyyymmdd = file[-11:-3]

            with netCDF4.Dataset(file, "r") as nc:
                tic = nc.variables['tic'][:]

            masked_labeled_leads_1, lead_idx_1 = post_process_tic(np.ma.where(mask1, tic, 0))
            sdomain1[str(yyyymmdd)] = int(len(np.unique(masked_labeled_leads_1)))

            masked_labeled_leads_2, lead_idx_2 = post_process_tic(np.ma.where(mask2, tic, 0))
            sdomain2[str(yyyymmdd)] = int(len(np.unique(masked_labeled_leads_2)))

        with open(f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}/arrays/december_counts_s1.p", "wb") as fp:
            pickle.dump(sdomain1, fp, protocol = pickle.HIGHEST_PROTOCOL)

        with open(f"{NOWWIND_ROOT}/LeadAnalysis/precomputed/{weights}/arrays/december_counts_s2.p", "wb") as fp:
            pickle.dump(sdomain2, fp, protocol = pickle.HIGHEST_PROTOCOL)
        

    df1 = pd.DataFrame(list(sdomain1.items()), columns=['date', 'counts'])
    df1.index = pd.to_datetime(df1['date'], format='%Y%m%d')
    df1_mean = df1['counts'].resample('ME').mean().dropna()
    df1_mean = df1_mean[df1_mean.index.month == 12]
    df1_mean = df1_mean.to_frame("counts")
    df1_mean['year'] = df1_mean.index.year

    linfit1 = smf.ols(formula = "counts ~ year", data = df1_mean).fit()
    print(linfit1.summary())

    pred = linfit1.get_prediction(df1_mean)
    pred_summary = pred.summary_frame(alpha = 0.05)
    y_fit1 = pred_summary['mean']
    ci1_lower = pred_summary["mean_ci_lower"]
    ci1_upper = pred_summary["mean_ci_upper"]


    ax2.plot(df1_mean.index, df1_mean["counts"], marker = 'o', ls = '', alpha = 0.4)
    ax2.plot(df1_mean.index, y_fit1, color = "red")
    ax2.grid(True)
    ax2.fill_between(df1_mean.index, ci1_lower, ci1_upper, color = "red", alpha = 0.2)
    ax2.set_xlabel("Year", fontsize = base_font - 2)
    ax2.xaxis.set_major_locator(mdates.YearLocator(8))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    ax2.annotate(
        "Beaufort Sea", xy = (0.02, 0.93), xycoords = "axes fraction",
        ha = "left", va = "top", fontsize = base_font - 2, fontweight = "bold",
        bbox = dict(facecolor = "white", edgecolor = "none", alpha = 0.75, pad = 2)
        )

    df2 = pd.DataFrame(list(sdomain2.items()), columns=['date', 'counts'])
    df2.index = pd.to_datetime(df2['date'], format='%Y%m%d')
    df2_mean = df2['counts'].resample('ME').mean().dropna()
    df2_mean = df2_mean[df2_mean.index.month == 12]
    df2_mean = df2_mean.to_frame("counts")
    df2_mean["year"] = df2_mean.index.year

    linfit2 = smf.ols(formula = "counts ~ year", data = df2_mean).fit()
    print(linfit2.summary())

    pred = linfit2.get_prediction(df2_mean)
    pred_summary = pred.summary_frame(alpha = 0.05)
    y_fit2 = pred_summary["mean"]
    ci2_lower = pred_summary["mean_ci_lower"]
    ci2_upper = pred_summary["mean_ci_upper"]


    ax1.plot(df2_mean.index, df2_mean["counts"], marker = 'o', ls = '', alpha = 0.4)
    ax1.plot(df2_mean.index, y_fit2, color = "red")
    ax1.grid(True)
    ax1.fill_between(df2_mean.index, ci2_lower, ci2_upper, color = "red", alpha = 0.2)
    ax1.tick_params(axis = 'x', which = 'both', bottom = False, labelbottom = False)
    ax1.set_title("Uniquely identified leads", fontsize = base_font, fontweight = "bold")
    ax1.annotate(
        "Chukchi Sea", xy = (0.02, 0.1), xycoords = "axes fraction",
        ha = "left", va = "top", fontsize = base_font - 2, fontweight = "bold",
        bbox = dict(facecolor = "white", edgecolor = "none", alpha = 0.75, pad = 2)
        )

    p1 = ax1.get_position()
    p2 = ax2.get_position()

    fig.text(
        min(p1.x0, p2.x0) - 0.04, (p1.y0 + p2.y1) / 2,
        "December lead count", rotation =  90, ha = "center", va = "center",
        fontsize = base_font - 2
    )


    return fig, ax1, ax2