"""Fine-tune NeurOST for one experiment, one region and one seed.

Usage, from the root of the repository:
    python -u my_work/scripts/3_training/train.py <experiment> <region> [--seed 0] [--check] [--overwrite]
Examples:
    python -u my_work/scripts/3_training/train.py one_nadir_ssh gulf_stream
    python -u my_work/scripts/3_training/train.py anomalies azores --seed 1

Experiments (see common.py): one_nadir_ssh, one_nadir_ssh_sst, two_nadirs_ssh, two_nadirs_ssh_sst, anomalies.
Regions: gulf_stream, azores.
Training on the 30 random patches of the region; validation and test on the evaluation patch.
--check: evaluate the original NeurOST and stop before training (do it before any long run).
--batch-size: 4 for every experiment of the report (default); another value is a test, saved in
  my_work/runs/<experiment>_batch<B>/ so that it never replaces the main runs.
--lr: 3e-5 for every experiment of the report (default); another value is a test, saved in
  my_work/runs/<experiment>_lr<LR>/ (or _batch<B>_lr<LR>).
--sst: "complete" for every experiment of the report (default); "grande" or "fine" gives the network only the
  large-scale or fine-scale part of the SST (test, saved in my_work/runs/<experiment>_sst_<grande|fine>/).
--steps: 3000 for every experiment of the report (default); another value is a test, saved in
  my_work/runs/<experiment>_..._steps<N>/.

Outputs: my_work/runs/<experiment>/<region>_seed<seed>.json (curves and scores) and .pt (weights of the best step).
"""
import argparse
import json
import time

import torch

import common as C


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=C.EXPERIMENTS)
    parser.add_argument("region", choices=C.REGIONS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check", action="store_true", help="stop before training")
    parser.add_argument("--batch-size", type=int, default=C.BATCH_SIZE, help="training batch size (default 4)")
    parser.add_argument("--lr", type=float, default=C.LEARNING_RATE, help="learning rate (default 3e-5)")
    parser.add_argument("--sst", choices=["complete", "grande", "fine"], default="complete",
                        help="SST given to the network: full (default), large-scale or fine-scale part only")
    parser.add_argument("--steps", type=int, default=C.N_STEPS, help="number of training steps (default 3000)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing result")
    args = parser.parse_args()
    C.SST_VARIANT = "" if args.sst == "complete" else f"_{args.sst}"
    C.N_STEPS = args.steps

    output = C.result_path(args.experiment, args.region, args.seed, batch_size=args.batch_size, lr=args.lr,
                           sst=args.sst, steps=args.steps)
    if not args.check and not args.overwrite and output.exists():
        parser.error(f"{output} already exists (add --overwrite to replace it)")

    model_name = C.EXPERIMENTS[args.experiment]["model"]
    train_set, val_set, test_set, scale = C.datasets(args.experiment, args.region)
    val, test = C.loader(val_set), C.loader(test_set)
    results = {"experiment": args.experiment, "region": args.region, "seed": args.seed, "batch_size": args.batch_size,
               "lr": args.lr, "sst": args.sst, "steps": args.steps,
               "n": {"train": len(train_set), "val": len(val_set), "test": len(test_set)}}
    print(f"{args.experiment}, {args.region} | {results['n']} | 1 normalised unit = {100 * scale:.2f} cm", flush=True)

    if args.experiment == "anomalies":
        results["anomaly_scale_m"] = scale
        # The reference alone is a network that predicts a zero anomaly: its RMSE is the RMS of the target.
        results["reference_only"] = {name: reference_only_rmse(d, scale) for name, d in (("val", val), ("test", test))}
        print("reference alone:", results["reference_only"], flush=True)
    model = C.load_model(model_name)
    results["before"] = {"val": C.rmse_cm(model, val, scale), "test": C.rmse_cm(model, test, scale)}
    del model
    print("original NeurOST, before training:", results["before"], flush=True)
    if args.check:
        return

    start = time.time()
    scores, weights = C.train(model_name, train_set, val, test, args.seed, scale, args.batch_size, args.lr)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights, output.with_suffix(".pt"))
    json.dump({**results, "seconds": time.time() - start, **scores}, open(output, "w"), indent=1)
    print(f"DONE: test {scores['test']:.3f} cm (best step {scores['best_step']}) -> {output}")


def reference_only_rmse(data_loader, scale):
    """RMSE (cm) of the reference alone, i.e. of a network that would predict a zero anomaly."""
    squared, n = 0.0, 0.0
    for _, y in data_loader:
        target = y[:, C.DAY, :, 2]
        squared += float((target ** 2).sum())
        n += float((target != 0).sum())
    return 100 * scale * (squared / n) ** 0.5


if __name__ == "__main__":
    main()
