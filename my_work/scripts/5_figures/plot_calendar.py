"""Calendar of the examples: one dot per example, coloured by set (train / val / test), Gulf Stream.

The split follows a 231-day pattern repeated from 26/07/2023 (1_data/build_examples.py): 105 days of training,
21 days of gap, 21 days of validation, 21 days of gap, 42 days of test, 21 days of gap. Training uses the 30 random
patches; validation and test use the evaluation patch.

Usage, from the root of the repository:  python my_work/scripts/5_figures/plot_calendar.py
Output: my_work/figures/general/calendar.png
"""
import sys
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from style import C, GREY, NAVY, REGION_COLOURS, output_folder, plt

FIRST_DAY, LAST_DAY = pd.Timestamp("2023-07-26"), pd.Timestamp("2025-07-13")
COLOURS = {"train": REGION_COLOURS["gulf_stream"], "val": NAVY, "test": REGION_COLOURS["azores"]}


def main():
    train = C.examples("gulf_stream", "train", "train").meta
    evaluation = pd.concat([C.examples("gulf_stream", "eval", s).meta.assign(jeu=s) for s in ("val", "test")])
    used = pd.concat([train.assign(jeu="train"), evaluation])

    fig, ax = plt.subplots(figsize=(14, 2.2), constrained_layout=True)
    jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(used))       # small random vertical shift
    dates = pd.to_datetime(used.t_debut, format="mixed")
    size = np.where(used.jeu == "train", 2, 8)                           # few val / test examples: bigger dots
    ax.scatter(dates, 1.0 + jitter, c=[COLOURS[s] for s in used.jeu], s=size, lw=0, alpha=0.6)
    ax.set_ylim(0.6, 1.4)
    ax.set_xlim(FIRST_DAY, LAST_DAY)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)

    counts = used.jeu.value_counts()
    labels = {"train": f"train: {counts['train']:,} examples (30 patches)",
              "val": f"val: {counts['val']} (evaluation patch)",
              "test": f"test: {counts['test']} (evaluation patch)"}
    handles = [Patch(color=c, label=labels[s]) for s, c in COLOURS.items()]
    handles.append(Patch(facecolor="white", edgecolor=GREY, label="gap (21 days)"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.25), ncol=4)
    output = output_folder() / "calendar.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    print("written", output)


if __name__ == "__main__":
    if sys.argv[1:]:  # this script takes no argument: print the help instead of running
        sys.exit(__doc__)
    main()
