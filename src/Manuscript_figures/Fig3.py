# Figure 3: Large scale, ensemble behvaiour and reconstruction fidelity

import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path().resolve().parent)
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from matplotlib import pyplot as plt, patches as mpatches
from cartopy import crs as ccrs

from config.paths import PATH_VISUALIZATION

from Visualization.visualize_tb37v import tb37v_example, tb_dists
from Validation.PSD.psd_statistics import resolution_enhancement
from Validation.RMSE.inspect_rmse_spread import rmse_spread_skill
from Validation.SpreadSkillIceEdge.IIEE_clustering import IIEE_spread_skill
from Manuscript_figures.figure_utils import add_panel_label

FIG_OUT_PATH = f"{PROJECT_ROOT}/Manuscript_figures"

BASE_FONT = 16
map_proj = ccrs.NorthPolarStereo(central_longitude=-45, true_scale_latitude=70)

mosaic_str = """
             aehk
             aehk
             aehk
             behk
             bfim
             bfim
             cfim
             cfim
             cgjl
             dgjl
             dgjl
             dgjl
             """

fig, ax = plt.subplot_mosaic(mosaic_str,
                             figsize = (16, 14),
                             layout = "compressed",
                             per_subplot_kw = {
                                "a": {"projection": map_proj},
                                "b": {"projection": map_proj},
                                "c": {"projection": map_proj},
                                "d": {"projection": map_proj},
                             }
)

fig, ax['a'], ax['b'], ax['c'], ax['d'] = tb37v_example(fig, ax['a'], ax['b'], ax['c'], ax['d'], base_font=BASE_FONT)
fig, ax['e'], ax['f'], ax['g'] = tb_dists(fig, ax['e'], ax['f'], ax['g'], base_font=BASE_FONT)
fig, ax['h'], ax['i'], ax['j'] = resolution_enhancement(fig, ax['h'], ax['i'], ax['j'], base_font=BASE_FONT)
fig, ax['k'] = rmse_spread_skill(fig, ax['k'], 2024, base_font=BASE_FONT)
fig, ax['m'] = rmse_spread_skill(fig, ax['m'], 2003, base_font=BASE_FONT)
fig, ax['l'] = IIEE_spread_skill(fig, ax['l'], base_font=BASE_FONT)

ax['k'].get_legend().remove()

fig.get_layout_engine().set(wspace=0.03, hspace=0.05, w_pad=0.02, h_pad =0.02)

fig.canvas.draw()

a_top = ax['a'].get_position().y1
d_left = ax['k'].get_position().x0 - 0.02

add_panel_label(fig, ax['a'], 'a', y = a_top)
add_panel_label(fig, ax['e'], 'b', y = a_top, dx = -0.02)
add_panel_label(fig, ax['h'], 'c', y = a_top, dx = -0.02)
add_panel_label(fig, ax['k'], 'd', x = d_left)
add_panel_label(fig, ax['l'], 'e', x = d_left)




fig.savefig("Fig3.png", dpi = 300, bbox_inches = "tight")