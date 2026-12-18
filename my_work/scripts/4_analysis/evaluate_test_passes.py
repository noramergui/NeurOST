"""Run the fine-tuned models of one experiment on all the test passes of one region, and save what the other analyses
and figures need.

For every KaRIn point of every test pass (evaluation patch), we save:
  truth      KaRIn SSH (m)
  reference  merged NeurOST reference map (2 nadirs + SST, 30 days), read at the point
  before     original NeurOST (before fine-tuning), with the inputs of the experiment
  seed0..2   fine-tuned models, one per seed
and where the point is: example number, date, test period, distance to the nadir track (km).
For the anomalies, "before" and "seedN" are already reference + predicted anomaly, so every column is an SSH.

We also save the day-15 maps (128 x 128) of the original NeurOST and of seed 0, for the spectra and the map figures.

Usage, from the root of the repository:
    python my_work/scripts/4_analysis/evaluate_test_passes.py <experiment> <region>
    python my_work/scripts/4_analysis/evaluate_test_passes.py all          (the 5 experiments, both regions)
Outputs, in my_work/donnees/analyses/test_passes/:
    <experiment>_<region>_points.parquet   one row per KaRIn point
    <experiment>_<region>_maps.npz         maps and nadir tracks, one per test pass
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3_training"))
import common as C

OUTPUT = C.DATA / "analyses" / "test_passes"


def test_period(date):
    """The three test blocks of the calendar."""
    if date < pd.Timestamp("2024-03-01"):
        return "Jan–Feb 2024"
    return "Aug–Oct 2024" if date.year == 2024 else "Apr–May 2025"


def distance_to_track(nadir_image, points):
    """Distance (km) of each KaRIn point to the straight line fitted through the nadir cells of the pass."""
    rows, cols = np.nonzero(nadir_image)
    # centre of each nadir cell in metres, same convention as the KaRIn points (row 0 is the northern edge)
    xy = np.column_stack([-C.L / 2 + (cols + 0.5) * C.L / C.N, -C.L / 2 + (C.N - 1 - rows + 0.5) * C.L / C.N])
    centre = xy.mean(axis=0)
    direction = np.linalg.svd(xy - centre, full_matrices=False)[2][0]        # main direction of the track
    normal = np.array([-direction[1], direction[0]])
    return np.abs((points[:, :2] - centre) @ normal) / 1e3


def network_output(model, x):
    """Day-15 output of the network, as a (128, 128) map, in normalised units."""
    with torch.no_grad():
        return model(x[None].to(C.device))[0, C.DAY, 0].cpu().numpy()


def at_points(output_map, y, n):
    """Network output read at the n KaRIn points of target y (bilinear interpolation, as in the NeurOST loss)."""
    out = torch.from_numpy(output_map)[None, None].to(C.device)
    return C.interpolate_values(out, y[None, C.DAY, :n, :2].to(C.device))[0].cpu().numpy()


def evaluate(experiment, region):
    inputs = C.EXPERIMENTS[experiment]["inputs"]
    model_name = C.EXPERIMENTS[experiment]["model"]
    scale = None
    if inputs == "anomalies":
        scale = json.load(open(C.result_path(experiment, region, 0)))["anomaly_scale_m"]
    test = C.datasets(experiment, region, scale)[2]
    base = test if inputs == "one_nadir" else test.ds              # the plain SWOT examples behind the dataset
    ref_karin, _, ref_cells = C.reference_values(base, region, "eval")

    models = {"before": C.load_model(model_name)}
    for seed in C.SEEDS:
        models[f"seed{seed}"] = C.load_model(model_name, C.result_path(experiment, region, seed, ".pt"))

    rows, maps = [], {"before": [], "seed0": []}
    for i in range(len(test)):
        x, y = test[i]
        points = base.karin_points(i)
        n = len(points)
        date = pd.Timestamp(base.meta.t_debut.iat[i])
        table = pd.DataFrame({"example": i, "date": date.strftime("%Y-%m-%d"), "period": test_period(date),
                              "x_km": points[:, 0] / 1e3, "y_km": points[:, 1] / 1e3,
                              "distance_km": distance_to_track(base.inputs[i], points),
                              "truth": points[:, 2], "reference": ref_karin[i, :n]})
        for name, model in models.items():
            out = network_output(model, x)
            if inputs == "anomalies":
                table[name] = ref_karin[i, :n] + at_points(out, y, n) * scale     # reference + predicted anomaly
                full_map = ref_cells[i] + out * scale
            else:
                table[name] = at_points(out, y, n) * C.STD_SSH + C.MEAN_SSH       # back to SSH in metres
                full_map = out * C.STD_SSH + C.MEAN_SSH
            if name in maps:
                maps[name].append(full_map.astype(np.float32))
        rows.append(table)
        if (i + 1) % 20 == 0:
            print(f"{experiment} {region}: {i + 1} / {len(test)} passes", flush=True)

    points = pd.concat(rows, ignore_index=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    points.to_parquet(OUTPUT / f"{experiment}_{region}_points.parquet")

    # nadir tracks, for the figures: the pass itself, and for the 2-nadir inputs all the tracks of the 30 days
    pass_track = base.inputs != 0
    all_tracks = (np.stack([test.tracks[r] != 0 for r in test.rows]).any(axis=1) if inputs == "two_nadirs"
                  else pass_track)
    np.savez_compressed(OUTPUT / f"{experiment}_{region}_maps.npz", before=np.stack(maps["before"]),
                        seed0=np.stack(maps["seed0"]), reference=ref_cells.astype(np.float32),
                        pass_track=pass_track, all_tracks=all_tracks,
                        files=base.meta.fichier.values.astype(str), dates=base.meta.t_debut.values.astype(str))

    rmse = lambda col: 100 * np.sqrt(np.nanmean((points[col] - points.truth) ** 2))
    print(f"{experiment} {region}: {len(test)} passes, {len(points)} points | RMSE (cm): reference {rmse('reference'):.3f}, "
          f"before {rmse('before'):.3f}, " + ", ".join(f"seed {s} {rmse(f'seed{s}'):.3f}" for s in C.SEEDS), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["all"]:
        for experiment in C.EXPERIMENTS:
            for region in C.REGIONS:
                evaluate(experiment, region)
    elif len(sys.argv) == 3 and sys.argv[1] in C.EXPERIMENTS and sys.argv[2] in C.REGIONS:
        evaluate(sys.argv[1], sys.argv[2])
    else:
        sys.exit(__doc__)
