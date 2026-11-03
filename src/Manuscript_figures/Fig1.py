# Figure 1: Reconstructing an AMSR-like Arctic sea ice record back to 1992


# --------------
# |            |
# |     a      |
# |
# |-------------
# |       |
# |  b        c 
# |
# -------------- 

import sys
import pathlib
PROJECT_ROOT = str(pathlib.Path().resolve().parent)
sys.path.insert(0, PROJECT_ROOT)

from matplotlib import pyplot as plt, image as mimage, patches as mpatches
from cartopy import crs as ccrs

from config.paths import PATH_VISUALIZATION
from Visualization.dataset_and_lead_product_timeline import simple_data_timeline
from Visualization.northern_hemisphere_polar_plot import reconstruction_concept
# from Validation.PSD.psd_statistics import resolution_enhancement
from Manuscript_figures.figure_utils import add_flow_arrow, add_panel_label



FIG_OUT_PATH = f"{PROJECT_ROOT}/Manuscript_figures"

BOTTOM_ROW_BASE_FONT = 16

mosaic_str = """
             aaaa
             bcde
             """

tikz_schematic = mimage.imread("diffusion_schematic.png")

MAP_WIDTH_RATIO = 1.15

gridspec_kw = {
    "height_ratios": [2, 1.3],
    "width_ratios": [MAP_WIDTH_RATIO, 1.25, MAP_WIDTH_RATIO, MAP_WIDTH_RATIO],
    "wspace": 0.3,
}

map_proj = ccrs.NorthPolarStereo(central_longitude=-45, true_scale_latitude=70)

fig, ax = plt.subplot_mosaic(mosaic_str, 
                            gridspec_kw=gridspec_kw,
                            per_subplot_kw={
                            'b': {"projection": map_proj},
                            'd': {"projection": map_proj},
                            'e': {"projection": map_proj},
                            }
                            )

fig, ax['a'] = simple_data_timeline(fig, ax['a'])

fig, ax['b'], ax['d'], ax['e'] = reconstruction_concept(fig, ax['b'], ax['d'], ax['e'], base_font=BOTTOM_ROW_BASE_FONT)


ax['c'].imshow(tikz_schematic)
ax['c'].spines['top'].set_visible(False)
ax['c'].spines['bottom'].set_visible(False)
ax['c'].spines['left'].set_visible(False)
ax['c'].spines['right'].set_visible(False)
ax['c'].set_xticklabels([])
ax['c'].set_xticks([])
ax['c'].set_yticklabels([])
ax['c'].set_yticks([])

# fig, ax['f'] = resolution_enhancement(fig, ax['f'], base_font=BOTTOM_ROW_BASE_FONT)

fig.tight_layout()

b_left = ax['b'].get_position().x0
b_top = ax['b'].get_position().y1
a_top = ax['c'].get_position().y1

add_panel_label(fig, ax['a'], 'a', dy = 0.005, x = b_left)
add_panel_label(fig, ax['b'], 'b', y = b_top + 0.05)
# add_panel_label(fig, ax['f'], 'c', y = b_top + 0.05, dx = -0.01)

add_flow_arrow(fig, ax['b'], ax['c'])
add_flow_arrow(fig, ax['c'], ax['d'])
add_flow_arrow(fig, ax['d'], ax['e'])

fig.savefig("Fig1.png", dpi = 300, bbox_inches = 'tight')