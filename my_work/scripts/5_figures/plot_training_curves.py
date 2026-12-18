"""Training curves of one experiment: training loss and validation RMSE along the steps, Gulf Stream and Azores.

2 x 2 panels: one row per region; left, the training loss (mean over each block of 100 steps; step 0 comes from
4_analysis/step0_loss.py); right, the validation RMSE (measured every 100 steps; step 0 = original NeurOST).
Line = mean of the 3 seeds, band = min-max, dot = best step of each seed (the weights we keep).
Part 1 (1 nadir): the dashed line is the level before training, which is also the reference.
Part 2: the dotted line is the reference map (validation RMSE; for the anomalies, also the loss of the reference alone,
i.e. of a zero predicted anomaly).

Usage, from the root of the repository:
    python my_work/scripts/5_figures/plot_training_curves.py <experiment>     (or "all")
Output: my_work/figures/<experiment>/training_curves.png
"""
import json
import sys

import numpy as np

from style import C, GREY, NAVY, REGION_COLOURS, REGION_NAMES, number, output_folder, plt

STEP0 = C.DATA / "analyses" / "training" / "step0_loss.json"


def figure(experiment):
    inputs = C.EXPERIMENTS[experiment]["inputs"]
    step0 = json.load(open(STEP0))[experiment]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), constrained_layout=True, sharex=True)
    for row, region in enumerate(C.REGIONS):
        runs = [json.load(open(C.result_path(experiment, region, seed))) for seed in C.SEEDS]
        colour = REGION_COLOURS[region]
        loss = np.column_stack([step0[region]["step0"], [r["train_loss"] for r in runs]])
        val = np.array([r["val_rmse"] for r in runs])
        steps = C.VAL_EVERY * np.arange(loss.shape[1])
        test = np.mean([r["test"] for r in runs])

        # dashed line: the network before training (shown only for part 1, where it is the reference);
        # dotted line: the reference map (part 2)
        before = "before training = reference" if inputs == "one_nadir" else None
        reference = None
        if inputs == "anomalies":
            reference = ("reference alone", runs[0]["reference_only"]["val"])
        elif inputs == "two_nadirs":
            anomaly_run = json.load(open(C.result_path("anomalies", region, 0)))
            reference = ("reference map", anomaly_run["reference_only"]["val"])

        ax = axes[row, 0]
        ax.plot(steps, loss.mean(0), color=colour, lw=2)
        ax.fill_between(steps, loss.min(0), loss.max(0), color=colour, alpha=0.2, lw=0)
        if before:
            ax.axhline(loss[:, 0].mean(), color=GREY, ls="--", lw=1.2, label=f"{before}: {number(loss[:, 0].mean(), 3)}")
        if "reference_only" in step0[region]:
            level = step0[region]["reference_only"]
            ax.axhline(level, color=NAVY, ls=":", lw=1.5, label=f"reference alone: {number(level, 3)}")
        ax.set_title(f"{REGION_NAMES[region]}: training loss", loc="left")
        ax.set_ylabel("loss (normalised units)")
        ax.legend(loc="best", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)

        ax = axes[row, 1]
        ax.plot(steps, val.mean(0), color=colour, lw=2, label="validation (mean of the 3 seeds)")
        ax.fill_between(steps, val.min(0), val.max(0), color=colour, alpha=0.2, lw=0)
        if before:
            ax.axhline(val[:, 0].mean(), color=GREY, ls="--", lw=1.2, label=f"{before}: {number(val[:, 0].mean())} cm")
        if reference:
            ax.axhline(reference[1], color=NAVY, ls=":", lw=1.5, label=f"{reference[0]}: {number(reference[1])} cm")
        for r in runs:
            ax.plot(r["best_step"], r["best_val"], "o", color=colour, mec="white", ms=7)
        ax.set_title(f"{REGION_NAMES[region]}: validation RMSE (test: {number(test)} cm)", loc="left")
        ax.set_ylabel("RMSE (cm)")
        ax.legend(loc="best", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    for ax in axes[1]:
        ax.set_xlabel("training step")
    fig.suptitle(f"{C.EXPERIMENTS[experiment]['label']} · 30 random patches, 3 seeds "
                 "(band = min–max, dot = best step)", x=0.01, ha="left", fontsize=13, color=GREY)
    output = output_folder(experiment) / "training_curves.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print("written", output)


if __name__ == "__main__":
    if sys.argv[1:] == ["all"]:
        for experiment in C.EXPERIMENTS:
            figure(experiment)
    elif len(sys.argv) == 2 and sys.argv[1] in C.EXPERIMENTS:
        figure(sys.argv[1])
    else:
        sys.exit(__doc__)
