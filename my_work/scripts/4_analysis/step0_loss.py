"""Training loss at step 0 (original NeurOST, before fine-tuning) of every experiment, to complete the training curves,
whose first point is at step 100.

For each experiment, region and seed: 100 batches of 4 training examples drawn at random (with the seed of the
training), and the loss of the original NeurOST computed exactly as during training (same loss, dropout on, BatchNorm
frozen). It is therefore a point of the same kind as those of the curve (mean loss over 100 steps).
For the anomalies, we also compute the loss of the reference alone (zero predicted anomaly) over the whole training
set: it is the level to beat.

Usage, from the root of the repository:
    python my_work/scripts/4_analysis/step0_loss.py
Output: my_work/donnees/analyses/training/step0_loss.json, read by 5_figures/plot_training_curves.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3_training"))
import common as C

N_BATCHES = C.VAL_EVERY            # one point of the curve = mean loss over 100 steps
OUTPUT = C.DATA / "analyses" / "training" / "step0_loss.json"


def reference_only_loss(train_set):
    """Loss of a zero prediction (reference alone), averaged over batches of 4 covering the whole training set."""
    losses = []
    batches = DataLoader(train_set, batch_size=C.BATCH_SIZE, shuffle=True, num_workers=4,
                         generator=torch.Generator().manual_seed(0))
    for _, y in batches:
        y = y[:, C.DAY:C.DAY + 1].to(C.device)
        zero = torch.zeros(y.shape[0], 1, 1, C.N, C.N, device=C.device)
        losses.append(C.torch_tracked_mse_interp(zero, y).item())
    return float(np.mean(losses))


def main():
    results = {}
    for experiment in C.EXPERIMENTS:
        for region in C.REGIONS:
            scale = None
            if experiment == "anomalies":
                scale = json.load(open(C.result_path(experiment, region, 0)))["anomaly_scale_m"]
            train_set = C.datasets(experiment, region, scale)[0]
            model = C.load_model(C.EXPERIMENTS[experiment]["model"])
            result = {"step0": []}
            for seed in C.SEEDS:
                torch.manual_seed(seed)
                C.set_train_mode(model)
                batches = DataLoader(train_set, batch_size=C.BATCH_SIZE, shuffle=True, num_workers=4,
                                     generator=torch.Generator().manual_seed(seed))
                losses = []
                with torch.no_grad():
                    for k, (x, y) in enumerate(batches):
                        if k == N_BATCHES:
                            break
                        x, y = x.to(C.device), y.to(C.device)
                        losses.append(C.torch_tracked_mse_interp(model(x)[:, C.DAY:C.DAY + 1], y[:, C.DAY:C.DAY + 1]).item())
                result["step0"].append(float(np.mean(losses)))
            if experiment == "anomalies":
                result["reference_only"] = reference_only_loss(train_set)
            results.setdefault(experiment, {})[region] = result
            print(experiment, region, result, flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(OUTPUT, "w"), indent=1)
    print("written", OUTPUT)


if __name__ == "__main__":
    if sys.argv[1:]:  # this script takes no argument: print the help instead of running
        sys.exit(__doc__)
    main()
