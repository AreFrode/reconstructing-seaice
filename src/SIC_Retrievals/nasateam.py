from typing import Literal, cast

import numpy as np

# The nt-algorithm is adapted from:
# https://github.com/nsidc/pm_icecon/blob/main/pm_icecon/nt/compute_nt_ic.py

# For tiepoints, see:
# https://github.com/nsidc/pm_icecon/blob/main/pm_icecon/nt/tiepoints.py
TIEPOINTS = {
    "F08": {
        "19h": {"ow": 113.2, "fy": 235.5, "my": 198.5},
        "19v": {"ow": 183.4, "fy": 251.5, "my": 222.1},
        "37v": {"ow": 204.0, "fy": 242.0, "my": 184.2},
    },
    "F11": {
        "19h": {"ow": 113.6, "fy": 235.3, "my": 198.3},
        "19v": {"ow": 185.1, "fy": 251.4, "my": 222.5},
        "37v": {"ow": 204.8, "fy": 242.0, "my": 185.1},
    },
    "F13": {
        "19h": {"ow": 114.4, "fy": 235.4, "my": 198.6},
        "19v": {"ow": 185.2, "fy": 251.2, "my": 222.4},
        "37v": {"ow": 205.2, "fy": 241.1, "my": 186.2},
    },
    "F17": {
        "19h": {"ow": 113.4, "fy": 232.0, "my": 196.0},
        "19v": {"ow": 184.9, "fy": 248.4, "my": 220.7},
        "37v": {"ow": 207.1, "fy": 242.3, "my": 188.5},
    },
    "F18": {
        "19h": {"ow": 113.4, "fy": 232.0, "my": 196.0},
        "19v": {"ow": 184.9, "fy": 248.4, "my": 220.7},
        "37v": {"ow": 207.1, "fy": 242.3, "my": 188.5},
    },
    "AMSR": {
        # "19h": {"ow": 109.60, "fy": 234.73, "my": 196.75},
        # "19v": {"ow": 190.55, "fy": 253.07, "my": 225.80},
        # "37v": {"ow": 211.20, "fy": 244.16, "my": 193.78},
        "19h": {"ow": 111.8, "fy": 232.0, "my": 196.6},
        "19v": {"ow": 181.3, "fy": 248.7, "my": 220.0},
        "37v": {"ow": 203.1, "fy": 239.0, "my": 185.3},
    }
}

# For gradient thresholds, see:
# https://github.com/nsidc/pm_icecon/blob/main/pm_icecon/nt/params/gradient_thresholds.py
CDR_THRESHOLDS = {
    "F08": {
        "3719": 0.050,
        "2219": 0.045,
    },
    "F11": {
        "3719": 0.050,
        "2219": 0.045,
    },
    "F13": {
        "3719": 0.050,
        "2219": 0.045,
    },
    "F17": {
        "3719": 0.050,
        "2219": 0.045,
    },
    "F18": {
        "3719": 0.050,
        "2219": 0.045,
    },
    "AMSR": {
        "3719": 0.050,
        "2219": 0.045,
    }
}

def compute_nt_coefficients(sensor):
    tp_names = Literal["ow", "fy", "my"]
    tp = TIEPOINTS[sensor]
    diff = {}
    sums = {}

    for tp_name in ("ow", "fy", "my"):
        tp_name = cast(tp_names, tp_name)

        diff[tp_name] = {}
        diff[tp_name]["19v19h"] = tp["19v"][tp_name] - tp["19h"][tp_name]
        diff[tp_name]["37v19v"] = tp["37v"][tp_name] - tp["19v"][tp_name]

        sums[tp_name] = {}
        sums[tp_name]["19v19h"] = tp["19h"][tp_name] + tp["19h"][tp_name]
        sums[tp_name]["37v19v"] = tp["37v"][tp_name] + tp["19v"][tp_name]

    coef_a = (
        diff["my"]["19v19h"] * diff["ow"]["37v19v"]
        - diff["my"]["37v19v"] * diff["ow"]["19v19h"]
    )

    coef_b = (
        diff["my"]["37v19v"] * sums["ow"]["19v19h"]
        - diff["ow"]["37v19v"] * sums["my"]["19v19h"]
    )

    coef_c = (
        diff["ow"]["19v19h"] * sums["my"]["37v19v"]
        - diff["my"]["19v19h"] * sums["ow"]["37v19v"]
    )

    coef_d = (
        sums["my"]["19v19h"] * sums["ow"]["37v19v"]
        - sums["my"]["37v19v"] * sums["ow"]["19v19h"]
    )

    coef_e = (
        diff["fy"]["19v19h"] * (diff["my"]["37v19v"] - diff["ow"]["37v19v"])
        + diff["ow"]["19v19h"] * (diff["fy"]["37v19v"] - diff["my"]["37v19v"])
        + diff["my"]["19v19h"] * (diff["ow"]["37v19v"] - diff["fy"]["37v19v"])
    )

    coef_f = (
        diff["fy"]["37v19v"] * (sums["my"]["19v19h"] - sums["ow"]["19v19h"])
        + diff["ow"]["37v19v"] * (sums["fy"]["19v19h"] - sums["my"]["19v19h"])
        + diff["my"]["37v19v"] * (sums["ow"]["19v19h"] - sums["fy"]["19v19h"])
    )

    coef_g = (
        diff["fy"]["19v19h"] * (sums["ow"]["37v19v"] - sums["my"]["37v19v"])
        + diff["ow"]["19v19h"] * (sums["my"]["37v19v"] - sums["fy"]["37v19v"])
        + diff["my"]["19v19h"] * (sums["fy"]["37v19v"] - sums["ow"]["37v19v"])
    )

    coef_h = (
        sums["fy"]["37v19v"] * (sums["ow"]["19v19h"] - sums["my"]["19v19h"])
        + sums["ow"]["37v19v"] * (sums["my"]["19v19h"] - sums["fy"]["19v19h"])
        + sums["my"]["37v19v"] * (sums["fy"]["19v19h"] - sums["ow"]["19v19h"])
    )

    coef_i = (
        diff["fy"]["37v19v"] * diff["ow"]["19v19h"]
        - diff["fy"]["19v19h"] * diff["ow"]["37v19v"]
    )

    coef_j = (
        diff["ow"]["37v19v"] * sums["fy"]["19v19h"]
        - diff["fy"]["37v19v"] * sums["ow"]["19v19h"]
    )

    coef_k = (
        sums["ow"]["37v19v"] * diff["fy"]["19v19h"]
        - diff["ow"]["19v19h"] * sums["fy"]["37v19v"]
    )

    coef_l = (
        sums["fy"]["37v19v"] * sums["ow"]["19v19h"]
        - sums["fy"]["19v19h"] * sums["ow"]["37v19v"]
    )

    coefs = {
        'A': coef_a,
        'B': coef_b,
        'C': coef_c,
        'D': coef_d,
        'E': coef_e,
        'F': coef_f,
        'G': coef_g,
        'H': coef_h,
        'I': coef_i,
        'J': coef_j,
        'K': coef_k,
        'L': coef_l
    }

    return coefs


def compute_ratio(tb1, tb2):
    tb_diff = tb1 - tb2
    tb_sum = tb1 + tb2
    tb_sum[tb_sum == 0] = 1
    ratio = np.divide(tb_diff, tb_sum)

    return ratio


def calc_nasateam_conc(pr_1919, gr_3719, sensor):
    pr_gr_product = pr_1919 * gr_3719

    coefs = compute_nt_coefficients(sensor)

    dd = (
        coefs['E']
        + coefs['F'] * pr_1919
        + coefs['G'] * gr_3719
        + coefs['H'] * pr_gr_product
    )

    fy = (
        coefs['A']
        + coefs['B'] * pr_1919
        + coefs['C'] * gr_3719
        + coefs['D'] * pr_gr_product
    )

    my = (
        coefs['I']
        + coefs['J'] * pr_1919
        + coefs['K'] * gr_3719
        + coefs['L'] * pr_gr_product
    )
    

    dd[dd == 0] = 0.01
    
    conc = (fy + my) / dd * 100.0
    
    # Clamp conc to be above 0. Later, clamp to upper 100 as well
    conc[conc < 0] = 0

    return conc

def get_weather_filter_mask(
        gr_2219,
        gr_3719,
        gr_2219_threshold,
        gr_3719_threshold):
    weather_filter_mask = (
        (gr_2219 > gr_2219_threshold)
        | (gr_3719 > gr_3719_threshold)
    )

    return weather_filter_mask


def get_invalid_tbs_mask(
    tb19v,
    tb19h,
    tb37v):

    is_valid_tbs = (tb19v > 0) & (tb19h > 0) & (tb37v > 0)
    invalid_tbs = ~is_valid_tbs

    return invalid_tbs


def nasateam_sic(
    tb19v,
    tb19h,
    tb22v,
    tb37v,
    sensor):

    pr_1919 = compute_ratio(tb19v, tb19h)
    gr_3719 = compute_ratio(tb37v, tb19v)

    conc = calc_nasateam_conc(
        pr_1919,
        gr_3719,
        sensor
    )

    invalid_tb_mask = get_invalid_tbs_mask(
        tb19v,
        tb19h,
        tb37v
    )

    gr_2219 = compute_ratio(tb22v, tb19v)

    weather_filter_mask = get_weather_filter_mask(
        gr_2219,
        gr_3719,
        CDR_THRESHOLDS[sensor]["2219"],
        CDR_THRESHOLDS[sensor]["3719"]
    )
    conc[invalid_tb_mask | weather_filter_mask] = 0

    # Skip NT-land spillover correction, according to GH seems to be broken
    # Clamp upper conc
    conc[conc > 100] = 100

    return conc