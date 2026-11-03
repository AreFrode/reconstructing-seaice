# Figure 4: Validation of geophysical retrievals

import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path().resolve().parent)
sys.path.insert(0, PROJECT_ROOT)

import time
import numpy as np
from matplotlib import pyplot as plt, patches as mpatches
from cartopy import crs as ccrs

from config.paths import PATH_VISUALIZATION
from Visualization.visualize_sic import sic_example
from LeadAnalysis.overlay_TIC_MODIS import validate_against_modis
from NSIDC.inspect_nsidc0026 import validate_against_avhrr
from Manuscript_figures.figure_utils import add_panel_label

FIG_OUT_PATH = f"{PROJECT_ROOT}/Manuscript_figures"

BASE_FONT = 16
PANEL_LABEL_FONT = 22

mosaic_str = """
              aaabbbcccddd
              eeefffggghhh
              iiiijjjjkkkk
              llllmmmmnnnn
              """

gridspec_kw = {
    "wspace": 0.15,
    "hspace": 0.3
}

map_proj = ccrs.NorthPolarStereo(central_longitude=-45, true_scale_latitude=70)

fig, ax = plt.subplot_mosaic(mosaic_str,
                             figsize = (16, 22),
                             layout = "compressed",
                             per_subplot_kw={
                                 "a": {"projection": map_proj},
                                 "b": {"projection": map_proj},
                                 "c": {"projection": map_proj},
                                 "d": {"projection": map_proj},
                                 "e": {"projection": map_proj},
                                 "f": {"projection": map_proj},
                                 "g": {"projection": map_proj},
                                 "h": {"projection": map_proj},

                                 "i": {"projection": map_proj},
                                 "j": {"projection": map_proj},
                                 "k": {"projection": map_proj},
                                 "l": {"projection": map_proj},
                                 "m": {"projection": map_proj},
                                 "n": {"projection": map_proj},
                             })

fig.get_layout_engine().set(wspace = 0.03, hspace = 0.05, w_pad = 0.02, h_pad = 0.02)

fig, ax['a'], ax['b'], ax['c'], ax['d'], ax['e'], ax['f'], ax['g'], ax['h'] = sic_example(fig, ax['a'], ax['b'], ax['c'], ax['d'], ax['e'], ax['f'], ax['g'], ax['h'], base_font= BASE_FONT)

# Plot connecting box
lon0, lon1, lat0, lat1 = 0, 64, 70, 85

n = 200
top = np.column_stack([np.linspace(lon0, lon1, n), np.full(n, lat1)])
right = np.column_stack([np.full(n, lon1), np.linspace(lat1, lat0, n)])
bottom = np.column_stack([np.linspace(lon1, lon0, n), np.full(n, lat0)])
left = np.column_stack([np.full(n, lon0), np.linspace(lat1, lat0, n)])
boundary = np.concatenate([top, right, bottom, left])

xy = map_proj.transform_points(ccrs.PlateCarree(), boundary[:, 0], boundary[:, 1])
x, y = xy[:, 0], xy[:, 1]

x0, x1 = x.min(), x.max()
y0, y1 = y.min(), y.max()

xy_top = np.column_stack([np.linspace(x0, x1, n), np.full(n, y1)])
xy_right = np.column_stack([np.full(n, x1), np.linspace(y1, y0, n)])
xy_bottom = np.column_stack([np.linspace(x1, x0, n), np.full(n, y0)])
xy_left = np.column_stack([np.full(n, x0), np.linspace(y0, y1, n)])
xy_boundary = np.concatenate([xy_top, xy_right, xy_bottom, xy_left])

ax["a"].plot(xy_boundary[:, 0], xy_boundary[:, 1], transform = map_proj, color = 'red', lw = 1.5, zorder = 10)

pairs = [
    ((x1, y0), (1, 1)),
    ((x0, y0), (0, 1)),
]

for xyA, xyB in pairs:
    con = mpatches.ConnectionPatch(
        xyA = xyA, coordsA = "data", axesA = ax["a"],
        xyB = xyB, coordsB = "axes fraction", axesB = ax["e"],
        color = "red", lw = 1.5, zorder = 10
    )
    con.set_in_layout(False)
    fig.add_artist(con)

for spine in ax["e"].spines.values():
    spine.set_edgecolor("red")
    spine.set_linewidth(1.5)

fig, ax['i'], ax['j'], ax['k'] = validate_against_modis(fig, ax['i'], ax['j'], ax['k'], base_font=BASE_FONT)

# fig, ax['d'], ax['e'], ax['f'] = validate_against_avhrr(fig, ax['d'], ax['e'], ax['f'], grid = "european")
fig, ax['l'], ax['m'], ax['n'] = validate_against_avhrr(fig, ax['l'], ax['m'], ax['n'], base_font=BASE_FONT)


fig.canvas.draw()

a_left = ax['a'].get_position().x0

add_panel_label(fig, ax['a'], "a", x = a_left)
add_panel_label(fig, ax['i'], "b", x = a_left)
add_panel_label(fig, ax['l'], "c", x = a_left)

fig.savefig("Fig4.png", dpi = 300, bbox_inches = "tight")