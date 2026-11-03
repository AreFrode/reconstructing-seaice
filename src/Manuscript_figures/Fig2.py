import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path().resolve().parent)
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from matplotlib import pyplot as plt, patches as mpatches
from cartopy import crs as ccrs
from pyproj import Transformer

from config.paths import PATH_VISUALIZATION
from LeadAnalysis.inspect_regional_results import lead_reconsturction_timeline
from LeadAnalysis.LeadFrequency_difference import lead_frequency_difference
from LeadAnalysis.LeadGeometrySubdomain import visualize_statistics_subregion
from Manuscript_figures.figure_utils import add_panel_label
from Validation.SIC.sic_statistics import sic_cover_greenland, densify_polygon



FIG_OUT_PATH = f"{PROJECT_ROOT}/Manuscript_figures"

BASE_FONT = 14
PANEL_LABEL_FONT = 20

map_proj = ccrs.NorthPolarStereo(central_longitude=-45, true_scale_latitude=70)

mosaic_str = [
             [[["b"],["c"]], "a", "a", "e"],
             ["d", "d", "d", "d"],
]

gridspec_kw = {
    "height_ratios": [1.3, 1],
}

fig, ax = plt.subplot_mosaic(mosaic_str,
                             figsize = (12, 13),
                             gridspec_kw = gridspec_kw,
                             per_subplot_kw= {
                                 "a": {"projection": map_proj},
                             }
)


fig, ax['a'], edomaincoords, pdomaincoords = lead_frequency_difference(fig, ax['a'], base_font = BASE_FONT)
fig, ax['b'], ax['c'] = visualize_statistics_subregion(fig, ax['b'], ax['c'], base_font = BASE_FONT)

pairs = [
    ((edomaincoords[0], edomaincoords[2]), (1, 0))
]

for xyA, xyB in pairs:
    con = mpatches.ConnectionPatch(
        xyA = xyA, coordsA = "data", axesA = ax["a"],
        xyB = xyB, coordsB = "axes fraction", axesB = ax["c"],
        color = "red", lw = 1.0, zorder = 10
    )
    con.set_in_layout(False)
    fig.add_artist(con)

pairs = [
    ((pdomaincoords[0], pdomaincoords[2]), (1, 0))
]

for xyA, xyB in pairs:
    con = mpatches.ConnectionPatch(
        xyA = xyA, coordsA = "data", axesA = ax["a"],
        xyB = xyB, coordsB = "axes fraction", axesB = ax["b"],
        color = "red", lw = 1.0, zorder = 10
    )
    con.set_in_layout(False)
    fig.add_artist(con)


fig, ax['e'] = sic_cover_greenland(fig, ax['e'], base_font = BASE_FONT)

subdomain_corners = [
        (-27.5, 69),  # SW
        (18, 72),     # SE
        (21, 82),     # NE
        (-27.5, 82)   # NW
    ]


blon, blat = densify_polygon(subdomain_corners)
transformer = Transformer.from_crs(4326, 3411, always_xy=True)
bx, by = transformer.transform(blon, blat)

ax['a'].plot(bx, by, color = "r", lw = 1.5, transform = map_proj, zorder = 10)

con = mpatches.ConnectionPatch(
    xyA = (bx[200], by[200]), coordsA = "data", axesA = ax['a'],
    xyB = (0, 0), coordsB = "axes fraction", axesB = ax['e'],
    color = "red", lw = 1.0, zorder = 10
)
con.set_in_layout(False)
fig.add_artist(con)


fig, ax['d'] = lead_reconsturction_timeline(fig, ax['d'], base_font = BASE_FONT)


fig.canvas.draw()

e_pos = ax['e'].get_position()
shrink = 0.6
ax['e'].set_position([e_pos.x0, e_pos.y0 + (e_pos.height - shrink * e_pos.height) / 2, e_pos.width, shrink*e_pos.height])

c_yticks = ax['c'].yaxis.get_major_ticks()
c_yticks[1].tick1line.set_visible(False)
c_yticks[1].label1.set_visible(False)

b_left = ax['a'].get_position().x0
a_left = ax['b'].get_position().x0 - 0.05
a_top = ax['b'].get_position().y1

add_panel_label(fig, ax['a'], 'b', x = b_left, y = a_top, fontsize = PANEL_LABEL_FONT)
add_panel_label(fig, ax['b'], 'a', x = a_left, y = a_top, fontsize = PANEL_LABEL_FONT)
add_panel_label(fig, ax['e'], 'c', fontsize = PANEL_LABEL_FONT)
add_panel_label(fig, ax['d'], 'd', x = a_left, fontsize = PANEL_LABEL_FONT)

d_pos = ax['d'].get_position()
sensor_label_y = d_pos.y1 + 0.05 * d_pos.height
title_y = sensor_label_y + 0.005

fig.text(
    (d_pos.x0 + d_pos.x1) / 3.3, title_y, "Reconstructed pan-Arctic Lead Fraction",
    ha = "center", va = "bottom", fontsize = BASE_FONT, fontweight = "bold"
)


fig.savefig("Fig2.png", dpi = 300, bbox_inches = "tight")