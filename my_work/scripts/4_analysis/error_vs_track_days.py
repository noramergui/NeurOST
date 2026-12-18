"""How the error of the original NeurOST (no fine-tuning) drops when it is given more days of nadir tracks.

On the test passes of the Gulf Stream evaluation patch, the original NeurOST gets the SWOT nadir and Sentinel-6 tracks
(1_data/build_two_nadir_inputs.py) of days D-k to D+k around the pass (D = day 15), and nothing on the other days;
k = 0 (tracks of the day only) to 15 (all 30 days). Two models: SSH only, and SSH + SST (30 days of MUR SST).
Points of comparison, on the same passes:
  - the track of the pass alone (the input of part 1), before and after fine-tuning (3 seeds);
  - "predict 0": the variability of the SSH under the swath.
RMSE at the KaRIn points of day 15, as everywhere in the report.

Usage, from the root of the repository:  python my_work/scripts/4_analysis/error_vs_track_days.py
Output: my_work/donnees/analyses/test_passes/error_vs_track_days.json (read by 5_figures/plot_error_vs_track_days.py)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3_training"))
import common as C

HALF_WIDTHS = [0, 1, 2, 3, 5, 7, 10, 15]          # k: tracks of days D-k to D+k
OUTPUT = C.DATA / "analyses" / "test_passes" / "error_vs_track_days.json"


def rmse(model, inputs, targets):
    """RMSE (cm) over all the KaRIn points of day 15; model None = predict 0 (SSH = 0 m everywhere)."""
    squared_error = n = 0.0
    with torch.no_grad():
        for x, y in zip(inputs, targets):
            karin = y[C.DAY][y[C.DAY, :, 2] != 0].to(C.device)
            if model is None:
                predicted = torch.full_like(karin[:, 2], -C.MEAN_SSH / C.STD_SSH)   # 0 m in normalised units
            else:
                prediction = model(x[None].to(C.device))[:, C.DAY]
                predicted = C.interpolate_values(prediction, karin[None, :, :2])[0]
            squared_error += float(((predicted - karin[:, 2]) ** 2).sum())
            n += len(karin)
    return 100 * C.STD_SSH * np.sqrt(squared_error / n)


def main():
    two_nadirs = C.TwoNadirDataset("gulf_stream", "eval", "test")     # 2 nadirs x 30 days + SST
    one_nadir = C.examples("gulf_stream", "eval", "test", sst=True)   # track of the pass alone + SST
    assert list(two_nadirs.ds.meta.fichier) == list(one_nadir.meta.fichier)
    tracks, targets = zip(*[two_nadirs[i] for i in range(len(two_nadirs))])
    single_track = [one_nadir[i][0] for i in range(len(one_nadir))]
    days = torch.arange(C.N_DAYS)
    results = {"passes": len(targets), "half_widths": HALF_WIDTHS, "predict_zero": rmse(None, single_track, targets),
               "original_neurost": {}, "track_of_the_pass": {}}

    for name, experiment in (("ssh", "one_nadir_ssh"), ("ssh_sst", "one_nadir_ssh_sst")):
        channels = slice(None) if name == "ssh_sst" else slice(0, 1)    # drop the SST channel for the SSH model
        model = C.load_model(name)
        results["original_neurost"][name] = []
        for k in HALF_WIDTHS:
            kept = ((days - C.DAY).abs() <= k).float()[:, None, None]
            inputs = []
            for x in tracks:
                x = x.clone()
                x[:, 0] *= kept                                         # remove the tracks of the other days
                inputs.append(x[:, channels])
            results["original_neurost"][name].append(rmse(model, inputs, targets))
            print(name, f"D±{k}: {results['original_neurost'][name][-1]:.2f} cm", flush=True)
        alone = [x[:, channels] for x in single_track]
        fine_tuned = [rmse(C.load_model(name, C.result_path(experiment, "gulf_stream", seed, ".pt")), alone, targets)
                      for seed in C.SEEDS]
        results["track_of_the_pass"][name] = {"before": rmse(model, alone, targets), "fine_tuned": fine_tuned}
        print(name, "track of the pass alone:", results["track_of_the_pass"][name], flush=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(OUTPUT, "w"), indent=1)
    print("written", OUTPUT)


if __name__ == "__main__":
    if sys.argv[1:]:  # this script takes no argument: print the help instead of running
        sys.exit(__doc__)
    main()
