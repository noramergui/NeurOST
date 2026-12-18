"""Error statistics of one experiment on the test passes: RMSE over the whole swath, per test period and per
distance to the nadir, with 95 % confidence intervals of the gain, and number of passes that the fine-tuning improves.

Reads the output of evaluate_test_passes.py. The fine-tuned result is the mean of the RMSE of the 3 seeds.
The gain is compared to a baseline:
  "before"     original NeurOST with the same inputs (all experiments)
  "reference"  merged NeurOST reference map, 2 nadirs + SST (2-nadir experiments and anomalies)
Confidence interval of the gain: 2000 random draws of test passes (with replacement), within each test period.

Usage, from the root of the repository:
    python my_work/scripts/4_analysis/error_statistics.py <experiment> <region>
    python my_work/scripts/4_analysis/error_statistics.py all
Output: my_work/donnees/analyses/test_passes/<experiment>_<region>_errors.csv (and the table is printed)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3_training"))
import common as C

FOLDER = C.DATA / "analyses" / "test_passes"
DISTANCE_BANDS = [(8, 15), (15, 25), (25, 35), (35, 50), (50, 64)]
LOSS_BANDS = [(0, 25), (25, 35), (35, 100)]
SEEDS = [f"seed{s}" for s in C.SEEDS]
N_DRAWS = 2000


def baselines(experiment):
    return ["before"] if C.EXPERIMENTS[experiment]["inputs"] == "one_nadir" else ["reference", "before"]


def load_points(experiment, region):
    """Points of evaluate_test_passes.py, keeping only the points where every column is defined."""
    points = pd.read_parquet(FOLDER / f"{experiment}_{region}_points.parquet")
    columns = ["truth", "before"] + SEEDS + (["reference"] if "reference" in baselines(experiment) else [])
    return points[np.isfinite(points[columns]).all(axis=1)].reset_index(drop=True)


def rmse_cm(points, column):
    return 100 * np.sqrt(np.mean((points[column] - points.truth) ** 2))


def confidence_interval(points, baseline, rng):
    """95 % interval of the gain (%) of the fine-tuning over the baseline, by drawing test passes within each period."""
    columns = [baseline] + SEEDS
    errors = pd.DataFrame({c: (points[c] - points.truth) ** 2 for c in columns})
    errors["example"], errors["period"] = points.example, points.period
    per_pass = errors.groupby(["period", "example"])[columns].agg(["sum", "count"])
    gains = []
    for _ in range(N_DRAWS):
        drawn = pd.concat([per_pass.loc[p].iloc[rng.integers(0, len(per_pass.loc[p]), len(per_pass.loc[p]))]
                           for p in per_pass.index.unique(0)])
        rmse = {c: np.sqrt(drawn[(c, "sum")].sum() / drawn[(c, "count")].sum()) for c in columns}
        gains.append(100 * (1 - np.mean([rmse[s] for s in SEEDS]) / rmse[baseline]))
    return np.percentile(gains, [2.5, 97.5])


def statistics(experiment, region):
    points = load_points(experiment, region)
    rng = np.random.default_rng(0)
    periods = list(points.period.unique())
    groups = [("whole swath", points)]
    groups += [(p, points[points.period == p]) for p in periods]
    groups += [(f"{a}–{b} km", points[(points.distance_km >= a) & (points.distance_km < b)]) for a, b in DISTANCE_BANDS]
    rows = []
    for name, group in groups:
        row = {"group": name, "n_points": len(group)}
        for column in baselines(experiment) + SEEDS:
            row[column] = rmse_cm(group, column)
        row["fine_tuned"] = np.mean([row[s] for s in SEEDS])
        for baseline in baselines(experiment):
            row[f"gain_vs_{baseline}_%"] = 100 * (1 - row["fine_tuned"] / row[baseline])
            if name not in periods:            # intervals only for the whole swath and the distance bands
                row[f"low_{baseline}_%"], row[f"high_{baseline}_%"] = confidence_interval(group, baseline, rng)
        rows.append(row)
    table = pd.DataFrame(rows)

    # passes improved by the fine-tuning (mean of the seeds' squared errors on the pass, against each baseline)
    squared = pd.DataFrame({c: (points[c] - points.truth) ** 2 for c in baselines(experiment) + SEEDS})
    squared["example"] = points.example
    per_pass = squared.groupby("example").mean()
    fine_tuned = np.sqrt(per_pass[SEEDS]).mean(axis=1)
    improved = {b: int((fine_tuned < np.sqrt(per_pass[b])).sum()) for b in baselines(experiment)}

    FOLDER.mkdir(parents=True, exist_ok=True)
    table.to_csv(FOLDER / f"{experiment}_{region}_errors.csv", index=False)
    summary = {"passes": len(per_pass), "improved": improved,
               "best_steps": [json.load(open(C.result_path(experiment, region, s)))["best_step"] for s in C.SEEDS]}
    if experiment == "anomalies":
        summary["loss_by_distance"] = loss_by_distance(points, region)
    json.dump(summary, open(FOLDER / f"{experiment}_{region}_summary.json", "w"), indent=1, ensure_ascii=False)
    pd.set_option("display.width", 250)
    print(f"\n=== {experiment}, {region} ===\n" + table.round(2).to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False))


def loss_by_distance(points, region):
    """Anomalies: training loss (squared error divided by the scale S squared) of the reference and of the network,
    per distance band, with the share of the points."""
    scale = json.load(open(C.result_path("anomalies", region, 0)))["anomaly_scale_m"]
    result = {}
    for a, b in [(0, 100)] + LOSS_BANDS:
        group = points[(points.distance_km >= a) & (points.distance_km < b)]
        reference = np.mean((group.reference - group.truth) ** 2) / scale ** 2
        network = np.mean([np.mean((group[s] - group.truth) ** 2) for s in SEEDS]) / scale ** 2
        result[f"{a}-{b} km"] = {"share_%": 100 * len(group) / len(points), "reference": float(reference),
                                 "network": float(network), "change_%": float(100 * (network / reference - 1))}
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["all"]:
        for experiment in C.EXPERIMENTS:
            for region in C.REGIONS:
                statistics(experiment, region)
    elif len(sys.argv) == 3 and sys.argv[1] in C.EXPERIMENTS and sys.argv[2] in C.REGIONS:
        statistics(sys.argv[1], sys.argv[2])
    else:
        sys.exit(__doc__)
