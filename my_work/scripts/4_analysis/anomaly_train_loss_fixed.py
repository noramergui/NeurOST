"""Training loss of the anomaly experiment on a fixed subset of training examples, without the noise of training.

During training, each point of the loss curve is the mean over 100 steps of batches of 4 examples drawn at random,
with dropout on. Here the loss is computed on the same 400 training examples (drawn once, with seed 0), in the same
order, dropout off, for:
  - the reference alone (predicted anomaly = 0), the level to beat (about 1 by construction);
  - the original NeurOST weights (step 0);
  - the weights of the best validation step of each seed (runs/anomalies/<region>_seed<seed>.pt).
Only the weights of the best step are saved, so the whole curve cannot be recomputed without training again.
The spread of the loss from one batch of 4 to another shows how noisy the training curve is.

Usage, from the root of the repository:
    python my_work/scripts/4_analysis/anomaly_train_loss_fixed.py
Output: my_work/donnees/analyses/training/anomaly_train_loss_fixed.json (and a printed table)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3_training"))
import common as C

N_EXAMPLES = 400
OUTPUT = C.DATA / "analyses" / "training" / "anomaly_train_loss_fixed.json"


def batch_losses(model, batches):
    """Loss of each batch of 4 (same loss as in training). model=None: zero prediction (reference alone)."""
    losses = []
    with torch.no_grad():
        for x, y in batches:
            x, y = x.to(C.device), y[:, C.DAY:C.DAY + 1].to(C.device)
            out = torch.zeros(y.shape[0], 1, 1, C.N, C.N, device=C.device) if model is None else model(x)[:, C.DAY:C.DAY + 1]
            losses.append(C.torch_tracked_mse_interp(out, y).item())
    return np.array(losses)


def main():
    results = {}
    for region in C.REGIONS:
        runs = [json.load(open(C.result_path("anomalies", region, seed))) for seed in C.SEEDS]
        train_set = C.datasets("anomalies", region, runs[0]["anomaly_scale_m"])[0]
        subset = Subset(train_set, np.random.default_rng(0).choice(len(train_set), N_EXAMPLES, replace=False))
        batches = DataLoader(subset, batch_size=C.BATCH_SIZE, shuffle=False, num_workers=4)
        rows = {"reference alone": batch_losses(None, batches),
                "original NeurOST (step 0)": batch_losses(C.load_model("ssh"), batches)}
        for seed, run in zip(C.SEEDS, runs):
            weights = str(C.result_path("anomalies", region, seed)).replace(".json", ".pt")
            rows[f"seed {seed}, best step {run['best_step']}"] = batch_losses(C.load_model("ssh", weights), batches)
        results[region] = {name: {"mean": float(v.mean()), "batch_std": float(v.std())} for name, v in rows.items()}
        print(f"\n{region}: {N_EXAMPLES} fixed training examples, {len(batches)} batches of {C.BATCH_SIZE}")
        for name, v in rows.items():
            print(f"  {name:32s} loss {v.mean():.3f}   (std from one batch to another {v.std():.3f})")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(OUTPUT, "w"), indent=1)
    print("written", OUTPUT)


if __name__ == "__main__":
    if sys.argv[1:]:  # this script takes no argument: print the help instead of running
        sys.exit(__doc__)
    main()
