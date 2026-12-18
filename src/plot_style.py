"""
plot_style.py
My own color theme for every chart: colors of NYC subway lines (MTA official hex codes).
Each borough gets a train color so the charts look consistent across both notebooks.
"""

import matplotlib.pyplot as plt
import seaborn as sns

SUBWAY = {
    "ACE_blue": "#0039A6",
    "123_red": "#EE352E",
    "456_green": "#00933C",
    "NQRW_yellow": "#FCCC0A",
    "7_purple": "#B933AD",
    "BDFM_orange": "#FF6319",
    "G_lime": "#6CBE45",
    "JZ_brown": "#996633",
    "L_gray": "#A7A9AC",
}

BOROUGH_COLORS = {
    "Manhattan": SUBWAY["456_green"],
    "Brooklyn": SUBWAY["BDFM_orange"],
    "Queens": SUBWAY["7_purple"],
    "Bronx": SUBWAY["ACE_blue"],
    "Staten Island": SUBWAY["123_red"],
}
BOROUGH_ORDER = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]

ROOM_COLORS = {
    "Entire home/apt": SUBWAY["ACE_blue"],
    "Private room": SUBWAY["NQRW_yellow"],
    "Shared room": SUBWAY["JZ_brown"],
}

MODEL_COLORS = {
    "Baseline (median)": SUBWAY["L_gray"],
    "Linear Regression": SUBWAY["NQRW_yellow"],
    "Decision Tree": SUBWAY["BDFM_orange"],
    "Random Forest": SUBWAY["456_green"],
}

# blue -> yellow -> red for heat style plots (cold to expensive)
from matplotlib.colors import LinearSegmentedColormap
SUBWAY_CMAP = LinearSegmentedColormap.from_list(
    "subway", [SUBWAY["ACE_blue"], SUBWAY["NQRW_yellow"], SUBWAY["123_red"]]
)


def set_style():
    sns.set_theme(style="ticks", font="DejaVu Sans")
    plt.rcParams.update({
        "figure.figsize": (9, 5),
        "figure.dpi": 110,
        "axes.facecolor": "#FBFAF7",
        "figure.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#E3E1DB",
        "axes.grid": True,
        "grid.linestyle": "--",
    })


def save(fig, name):
    fig.savefig(f"../figures/{name}.png", bbox_inches="tight", dpi=130)
