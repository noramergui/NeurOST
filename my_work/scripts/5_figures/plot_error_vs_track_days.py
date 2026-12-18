"""Summary figure of part 1: error of the original NeurOST (no fine-tuning) as a function of the number of days of
nadir tracks it gets, compared with what the 1-nadir fine-tuning reaches with the track of the pass alone.

Usage, from the root of the repository (after 4_analysis/error_vs_track_days.py):
    python my_work/scripts/5_figures/plot_error_vs_track_days.py
Output: my_work/figures/general/error_vs_track_days.png
"""
import sys
import json

import numpy as np

from style import C, GREY, REGION_COLOURS, number, output_folder, plt

COLOURS = {"ssh": REGION_COLOURS["gulf_stream"], "ssh_sst": REGION_COLOURS["azores"]}
NAMES = {"ssh": "SSH only", "ssh_sst": "SSH + SST"}
X_ALONE = -3                                      # x position of "track of the pass alone"


def main():
    r = json.load(open(C.DATA / "analyses" / "test_passes" / "error_vs_track_days.json"))
    n_days = [2 * k + 1 if k < 15 else 30 for k in r["half_widths"]]    # days of tracks given to NeurOST
    fig, ax = plt.subplots(figsize=(11, 6.2), constrained_layout=True)
    ax.axvline(-1, color=GREY, lw=0.8)
    for name, colour in COLOURS.items():
        errors = r["original_neurost"][name]
        ax.plot(n_days, errors, "o-", color=colour, lw=2.2, ms=6,
                label=f"original NeurOST, {NAMES[name]}, SWOT nadir + Sentinel-6 tracks")
        ax.text(30.6, errors[-1], f"{number(errors[-1])} cm", color=colour, fontsize=11, va="center")
        # track of the pass alone: before (open circle) and after fine-tuning (filled circle), joined by an arrow
        alone = r["track_of_the_pass"][name]
        after = np.mean(alone["fine_tuned"])
        ax.plot(X_ALONE, alone["before"], "o", mfc="white", mec=colour, mew=2, ms=9)
        ax.plot(X_ALONE, after, "o", color=colour, ms=9)
        ax.annotate("", xy=(X_ALONE, after + 0.2), xytext=(X_ALONE, alone["before"] - 0.2),
                    arrowprops=dict(arrowstyle="->", color=colour, lw=1.8))
        y_text = 13.4 if name == "ssh" else 2.2
        ax.text(X_ALONE - 0.6, y_text, f"fine-tuning, {NAMES[name]}: {number(alone['before'])} → {number(after)} cm",
                color=colour, fontsize=11)
    ax.text(0.99, 0.97, f"predicting 0 (SSH variability): {number(r['predict_zero'])} cm, off the scale",
            transform=ax.transAxes, color=GREY, ha="right", va="top", fontsize=11)
    ax.set_xticks([X_ALONE, 1, 3, 5, 7, 11, 15, 21, 30],
                  ["track of\nthe pass\nalone", "1", "3", "5", "7", "11", "15", "21", "30"])
    ax.set_xlim(X_ALONE - 1.5, 34)
    ax.set_ylim(0, 14.5)
    ax.set_xlabel("days of nadir tracks given to NeurOST, centred on the pass")
    ax.set_ylabel("RMSE under the swath (cm)")
    ax.set_title(f"Gulf Stream, {r['passes']} test passes: more tracks do much better than fine-tuning",
                 loc="left")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.9))
    output = output_folder() / "error_vs_track_days.png"
    fig.savefig(output, dpi=170)
    print("written", output)


if __name__ == "__main__":
    if sys.argv[1:]:  # this script takes no argument: print the help instead of running
        sys.exit(__doc__)
    main()
