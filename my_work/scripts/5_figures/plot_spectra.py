"""Spectral figures of one experiment, compared with SWOT KaRIn on the test passes:
  spectra_global.png               PSD and spectral score over all the columns of the swath, Gulf Stream and Azores
  spectra_distance_<region>.png    the same, per distance to the nadir (columns at 10-20, 30-40, 50-60 km)
The effective resolution (wavelength where the score drops below 0.5) is written in the legend and saved in
my_work/donnees/analyses/test_passes/resolution_<experiment>.json.

Usage, from the root of the repository (after 4_analysis/compute_spectra.py for both regions):
    python my_work/scripts/5_figures/plot_spectra.py <experiment>     (or "all")
Outputs: my_work/figures/<experiment>/
"""
import json
import sys
from pathlib import Path

import numpy as np

from style import C, CURVE_COLOURS, GREY, REGION_NAMES, curve_names, output_folder, plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "4_analysis"))
from spectra import effective_resolution, psd, spectral_score

FOLDER = C.DATA / "analyses" / "test_passes"
DISTANCE_GROUPS = ["10–20 km", "30–40 km", "50–60 km"]


def series_key(experiment, curve):
    """Name of a series in spectra_<region>.npz."""
    return curve if curve == "reference" else f"{experiment}|{curve}"


def draw(psd_axis, score_axis, segments, group, experiment):
    """Draw SWOT and the curves of the experiment for one group of columns; return the effective resolutions."""
    swot = segments[f"{group}|swot"]
    k, p_swot = psd(swot)
    psd_axis.loglog(k, p_swot, ":", color=CURVE_COLOURS["swot"], lw=2.5, label="SWOT KaRIn")
    resolutions = {}
    for curve, label in curve_names(experiment):
        _, p_map, score = spectral_score(segments[f"{group}|{series_key(experiment, curve)}"], swot)
        resolutions[curve] = float(effective_resolution(k, score))
        psd_axis.loglog(k, p_map, color=CURVE_COLOURS[curve], lw=2.2, label=label)
        # NaN: the score stays below 0.5 even at the longest wavelength of the segments (400 km)
        resolution = "score < 0.5 everywhere" if np.isnan(resolutions[curve]) else f"λx {resolutions[curve]:.0f} km"
        score_axis.semilogx(k, score, color=CURVE_COLOURS[curve], lw=2.2, label=f"{label}: {resolution}")
    score_axis.axhline(0.5, color="black", ls=":", lw=1)
    score_axis.set_ylim(0, 1)
    score_axis.set_xlabel("wavenumber (cycles/km)")
    score_axis.legend(fontsize=10, loc="upper right")
    for axis in (psd_axis, score_axis):
        axis.axvspan(1 / 20, k.max(), color="grey", alpha=0.12, lw=0)     # below 20 km: KaRIn noise dominates
        axis.grid(alpha=0.3, which="both")
    psd_axis.secondary_xaxis("top", functions=(lambda z: 1 / np.maximum(z, 1e-9),
                                               lambda z: 1 / np.maximum(z, 1e-9))).set_xlabel("wavelength (km)")
    return resolutions, len(swot)


def figures(experiment):
    folder = output_folder(experiment)
    title = C.EXPERIMENTS[experiment]["label"]
    resolutions = {}
    segments = {region: np.load(FOLDER / f"spectra_{region}.npz") for region in C.REGIONS}

    # 1) all the columns together, one row per region
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    for row, region in enumerate(C.REGIONS):
        resolutions[(region, "all")], n = draw(axes[row, 0], axes[row, 1], segments[region], "all", experiment)
        axes[row, 0].set_title(f"{REGION_NAMES[region]}: PSD along the swath ({n} segments of 400 km)", loc="left")
        axes[row, 1].set_title(f"{REGION_NAMES[region]}: spectral score", loc="left")
        axes[row, 0].set_ylabel("PSD (m² / (cycles/km))")
        axes[row, 1].set_ylabel("1 − PSD(error) / PSD(SWOT)")
        axes[row, 0].legend(fontsize=10, loc="lower left")
    fig.suptitle(f"{title} · test passes, columns 10–60 km from the nadir · seed 0", x=0.01, ha="left",
                 fontsize=13, color=GREY)
    fig.savefig(folder / "spectra_global.png", dpi=150)
    plt.close(fig)

    # 2) per distance to the nadir, one figure per region
    for region in C.REGIONS:
        fig, axes = plt.subplots(2, 3, figsize=(19, 10), constrained_layout=True, sharex=True)
        for col, group in enumerate(DISTANCE_GROUPS):
            resolutions[(region, group)], n = draw(axes[0, col], axes[1, col], segments[region], group, experiment)
            axes[0, col].set_title(f"Columns {group} from the nadir", loc="left")
        axes[0, 0].set_ylabel("PSD (m² / (cycles/km))")
        axes[1, 0].set_ylabel("1 − PSD(error) / PSD(SWOT)")
        axes[0, 0].legend(fontsize=10, loc="lower left")
        fig.suptitle(f"{title} · {REGION_NAMES[region]}, test passes · seed 0", x=0.01, ha="left",
                     fontsize=13, color=GREY)
        fig.savefig(folder / f"spectra_distance_{region}.png", dpi=150)
        plt.close(fig)

    table = {f"{region}|{group}": values for (region, group), values in resolutions.items()}
    json.dump(table, open(FOLDER / f"resolution_{experiment}.json", "w"), indent=1, ensure_ascii=False)
    print(experiment, "effective resolution (km):")
    for key, values in table.items():
        print(f"  {key}: " + ", ".join(f"{c} {v:.0f}" for c, v in values.items()))


if __name__ == "__main__":
    if sys.argv[1:] == ["all"]:
        for experiment in C.EXPERIMENTS:
            figures(experiment)
    elif len(sys.argv) == 2 and sys.argv[1] in C.EXPERIMENTS:
        figures(sys.argv[1])
    else:
        sys.exit(__doc__)
