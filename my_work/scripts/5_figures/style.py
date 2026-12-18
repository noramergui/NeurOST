"""Colours and matplotlib settings shared by all the figure scripts, so that the figures of the report look alike."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                          # write image files, no window
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3_training"))
import common as C                             # noqa: E402  (regions, experiments, paths)

NAVY, GREY, LIGHT_GREY = "#0B3954", "#5C6B73", "#DDE4E9"
REGION_COLOURS = {"gulf_stream": "#087E8B", "azores": "#E07A1F"}
# one colour per curve type, the same in every figure
CURVE_COLOURS = {"swot": "black", "reference": NAVY, "before": "#8A8A8A", "seed0": "#257DE0"}
REGION_NAMES = {"gulf_stream": "Gulf Stream", "azores": "Azores"}

plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "axes.titlecolor": NAVY,
                     "axes.titlesize": 14, "axes.titleweight": "bold", "axes.grid": True, "grid.color": LIGHT_GREY,
                     "legend.frameon": False, "legend.fontsize": 11})


def number(value, decimals=2):
    """Number rounded for a figure label."""
    return f"{value:.{decimals}f}"


def curve_names(experiment):
    """Curves shown for an experiment: (key, label). The first one is the reference the fine-tuning is compared with:
    part 1 (1 nadir), the original NeurOST with the same inputs ("before"); part 2, the reference map."""
    inputs = C.EXPERIMENTS[experiment]["inputs"]
    if inputs == "one_nadir":
        return [("before", "original NeurOST (1-nadir reference)"), ("seed0", "after fine-tuning")]
    if inputs == "two_nadirs":
        return [("reference", "reference map"), ("seed0", "after fine-tuning")]
    return [("reference", "reference map"), ("seed0", "reference + predicted anomaly")]


def output_folder(experiment="general"):
    """my_work/figures/<experiment>/, or my_work/figures/general/ for the figures common to all experiments."""
    folder = C.FIGURES / experiment
    folder.mkdir(parents=True, exist_ok=True)
    return folder
