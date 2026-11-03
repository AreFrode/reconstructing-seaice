# Shared helpers
from matplotlib import patches as mpatches

def add_flow_arrow(fig, ax_from, ax_to, y = .5):
    arrow = mpatches.ConnectionPatch(
        xyA = (1.03, y), coordsA=ax_from.transAxes,
        xyB = (-0.03, y), coordsB=ax_to.transAxes,
        arrowstyle="->",
        mutation_scale=28,
        linewidth = 2.5,
        color = "black",
        zorder = 10,
    )
    fig.add_artist(arrow)

def add_panel_label(fig, ax, label, x = None, y = None, dx = 0.0, dy = 0.0, fontsize = 22):
    bbox = ax.get_position()
    fig.text(
        bbox.x0 + dx if x is None else x,
        bbox.y1 + dy if y is None else y,
        label,
        ha = 'left',
        va = 'bottom',
        fontsize = fontsize,
        fontweight = 'bold'
    )