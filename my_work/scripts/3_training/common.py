"""Code shared by training, evaluation and figures: regions, experiments, datasets, NeurOST models, training loop.

Not meant to be run: it is imported by train.py and by the analysis and figure scripts.

The five experiments of the report (EXPERIMENTS below):
  one_nadir_ssh       NeurOST gets only the nadir track of the pass (part 1)
  one_nadir_ssh_sst   same, plus 30 days of SST
  two_nadirs_ssh      NeurOST gets the SWOT nadir + Sentinel-6 tracks of 30 days (part 2, direct fine-tuning)
  two_nadirs_ssh_sst  same, plus 30 days of SST: these are the inputs of the reference map
  anomalies           the network gets (nadir - reference) and predicts (KaRIn - reference) (part 2)

To add a region: build its data (scripts in 1_data/ and 2_reference/), then add an entry to REGIONS.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset

# Root of the NeurOST repository: the first parent folder that contains src/interp_utils.py
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "interp_utils.py").exists())
sys.path += [str(ROOT), str(ROOT / "src"), str(Path(__file__).resolve().parents[1] / "1_data")]
from swot_dataset import SwotPassDataset, MEAN_SSH, STD_SSH, N_DAYS, N, L
from src.pytorch_losses import interpolate_values, torch_tracked_mse_interp
from src.simvp_model import SimVP_Model_no_skip, SimVP_Model_no_skip_sst

DATA = ROOT / "my_work" / "donnees"
RUNS = ROOT / "my_work" / "runs"
FIGURES = ROOT / "my_work" / "figures"
DAY = N_DAYS // 2                              # day of the pass in the 30-day window (15)
device = "cuda"

# Same protocol for every experiment
N_STEPS, VAL_EVERY, LEARNING_RATE, BATCH_SIZE = 3000, 100, 3e-5, 4
N_STEPS_REPORT = N_STEPS                       # train.py --steps changes N_STEPS for a test
SEEDS = (0, 1, 2)
# SST given to the network: "" = the full SST (every run of the report); "_grande" or "_fine" = its large-scale or
# fine-scale part only (test of notebooks/fine_tuning/04_sst_fine_echelle.ipynb, files donnees/sst_<...>_grande|fine_*).
# Set by train.py --sst.
SST_VARIANT = ""

# For each region, two sets of patches:
#   "train" : the 30 training patches, with randomly drawn centres (1_data/draw_random_patches.py)
#   "eval"  : the evaluation patch, used for validation and test
# examples : donnees/exemples_<examples>.npz and .csv (1_data/build_examples.py)
# sst      : donnees/sst_<sst>_feuilles.npy and _dates.npy (1_data/regrid_sst.py)
# sst_patch: index of the patch in the SST file (None = `feuille` column of the .csv)
# name     : donnees/reference_<name>.npz (2_reference/) and donnees/entrees_2sats_<name>.npy (1_data/build_two_nadir_inputs.py)
REGIONS = {
    "gulf_stream": dict(
        label="Gulf Stream",
        train=dict(examples="GS_aleatoire", sst="GS_aleatoire", sst_patch=None, name="GS_aleatoire"),
        eval=dict(examples="GS_feuille23", sst="GS_feuille23", sst_patch=0, name="feuille23"),
        eval_grid=(ROOT / "input_data/coord_grids_gulfstream.npy", 23),       # file, index of the evaluation patch
        box=(-65, -55, 34, 42),                                                # lon/lat box used for the spectra
        reference_maps=ROOT / "predictions/merged_products/NeurOST_SSH-SST_GS_swon_s6lr_test"),
    "azores": dict(
        label="Azores",
        train=dict(examples="Azo_aleatoire", sst="Azo_aleatoire", sst_patch=None, name="Azo_aleatoire"),
        eval=dict(examples="Azo_single", sst="Azo_single", sst_patch=None, name="Azo_single"),
        eval_grid=(DATA / "coord_grids_Azo_single.npy", 0),
        box=(-33, -24, 29, 37),
        reference_maps=ROOT / "predictions/merged_products/NeurOST_SSH-SST_Azo_swon_s6lr_test"),
}

# model: which NeurOST weights we start from; inputs: what the network gets
EXPERIMENTS = {
    "one_nadir_ssh": dict(model="ssh", inputs="one_nadir", label="1 nadir, SSH only"),
    "one_nadir_ssh_sst": dict(model="ssh_sst", inputs="one_nadir", label="1 nadir + SST"),
    "two_nadirs_ssh": dict(model="ssh", inputs="two_nadirs", label="2 nadirs without SST, direct fine-tuning"),
    "two_nadirs_ssh_sst": dict(model="ssh_sst", inputs="two_nadirs", label="2 nadirs + SST, direct fine-tuning"),
    "anomalies": dict(model="ssh", inputs="anomalies", label="2 nadirs + SST, learning the anomalies"),
}

# Original NeurOST weights, the starting point of every training
WEIGHTS = {"ssh": ROOT / "input_data/model_weights/simvp_ssh_ns1000000_global_weights_epoch45",
           "ssh_sst": ROOT / "input_data/model_weights/simvp_ssh_sst_ns1000000global_weights_epoch46"}


def result_path(experiment, region, seed, suffix=".json", batch_size=None, lr=None, sst=None, steps=None):
    """runs/<experiment>/<region>_seed<seed>.json (results) or .pt (weights). A batch size other than BATCH_SIZE, a
    learning rate other than LEARNING_RATE or a filtered SST (tests) go to
    runs/<experiment>_batch<batch_size>_lr<lr>_sst_<sst>/ (only the settings that differ), so that they never replace
    the main runs."""
    folder = experiment
    if batch_size not in (None, BATCH_SIZE):
        folder += f"_batch{batch_size}"
    if lr not in (None, LEARNING_RATE):
        folder += f"_lr{lr:g}"
    if sst not in (None, "complete"):
        folder += f"_sst_{sst}"
    if steps not in (None, N_STEPS_REPORT):
        folder += f"_steps{steps}"
    return RUNS / folder / f"{region}_seed{seed}{suffix}"


def evaluation_grid(region):
    """(128, 128, 2) lon/lat grid of the evaluation patch."""
    path, index = REGIONS[region]["eval_grid"]
    return np.load(path)[index]


# ---------- datasets ----------
def examples(region, patches, split, sst=False):
    """Nadir -> KaRIn pairs. patches: "train" (random patches) or "eval" (evaluation patch).
    With or without SST, the same examples are used: those whose 30 days all have SST."""
    r = REGIONS[region][patches]
    base = DATA / f"exemples_{r['examples']}"
    return SwotPassDataset(f"{base}.npz", f"{base}.csv", split=split, use_sst=sst,
                           sst_prefix=str(DATA / f"sst_{r['sst']}{SST_VARIANT}"), sst_patch=r["sst_patch"])


def rows_in_full_csv(ds, region, patches):
    """Row number of each example of ds in the full .csv: the reference values and the 2-nadir inputs are stored in
    the order of that file."""
    full = pd.read_csv(DATA / f"exemples_{REGIONS[region][patches]['examples']}.csv")
    key = ["fichier", "t_debut"] + (["feuille"] if "feuille" in full else [])
    full["row"] = np.arange(len(full))
    merged = ds.meta[key].merge(full[key + ["row"]], on=key, how="left")
    assert len(merged) == len(ds) and merged.row.notna().all(), "example not found in the full .csv"
    return merged.row.values.astype(int)


def reference_values(ds, region, patches):
    """Merged NeurOST reference map of the day of each example of ds (2_reference/extract_reference.py), in metres:
    at_karin (n, P) at the KaRIn points, at_cells (n, 128, 128) at the centre of every cell of the patch. NaN = no map."""
    rows = rows_in_full_csv(ds, region, patches)
    r = np.load(DATA / f"reference_{REGIONS[region][patches]['name']}.npz")
    return r["ref_cible"][rows], r["ref_entree"][rows], r["ref_carte"][rows]


class TwoNadirDataset(Dataset):
    """Same inputs as the reference map, usual KaRIn target.
    Channel 0: SSH of SWOT nadir and Sentinel-6 along their tracks over 30 days (1_data/build_two_nadir_inputs.py);
    channel 1: SST (left out with sst=False)."""

    def __init__(self, region, patches, split, sst=True):
        self.ds, self.sst = examples(region, patches, split, sst=True), sst
        self.rows = rows_in_full_csv(self.ds, region, patches)
        path = DATA / f"entrees_2sats_{REGIONS[region][patches]['name']}"
        if not os.path.exists(f"{path}.npy"):
            sys.exit(f"{path}.npy does not exist: run 1_data/build_two_nadir_inputs.py {region} first")
        self.tracks = np.load(f"{path}.npy", mmap_mode="r")
        self.available = np.load(f"{path}_faites.npy")[self.rows]       # False = inputs not computed

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        ssh = np.array(self.tracks[self.rows[i]])
        ssh[ssh != 0] = (ssh[ssh != 0] - MEAN_SSH) / STD_SSH
        x = x.clone()
        x[:, 0] = torch.from_numpy(ssh)
        return (x if self.sst else x[:, :1]), y


class AnomalyDataset(Dataset):
    """Everything is a difference to the reference map: input = nadir - reference, target = KaRIn - reference.
    The final product is reference + network output, so a network that outputs 0 gives back the reference.
    Points without reference are set to 0 ("no data"), so the loss ignores them.
    scale: standard deviation of (KaRIn - reference) over the training set (m), used to normalise."""

    def __init__(self, region, patches, split, scale=None):
        self.ds, self.scale = examples(region, patches, split), scale
        self.ref_karin, self.ref_nadir, self.ref_map = reference_values(self.ds, region, patches)

    def __len__(self):
        return len(self.ds)

    def anomalies(self, i):
        """In metres, not normalised: nadir anomaly image (0 = empty cell), KaRIn points, KaRIn anomaly."""
        nadir = self.ds.inputs[i].astype(np.float64)
        points = self.ds.karin_points(i).astype(np.float64)
        nadir_anomaly = np.where(nadir != 0, nadir - self.ref_nadir[i], 0.)
        return nadir_anomaly, points, points[:, 2] - self.ref_karin[i, :len(points)]

    def __getitem__(self, i):
        x, y = self.ds[i]
        nadir_anomaly, points, karin_anomaly = self.anomalies(i)
        x, y = x.clone(), y.clone()
        x[:, 0] = 0                            # the SSH channel only holds the nadir anomaly, on the day of the pass
        x[DAY, 0] = torch.from_numpy(np.nan_to_num(nadir_anomaly / self.scale, nan=0.).astype(np.float32))
        y[DAY, :len(points), 2] = torch.from_numpy(np.nan_to_num(karin_anomaly / self.scale, nan=0.).astype(np.float32))
        return x, y


def anomaly_scale(region):
    """Standard deviation (m) of KaRIn - reference over the training examples."""
    train = AnomalyDataset(region, "train", "train")
    return float(np.nanstd(np.concatenate([train.anomalies(i)[2] for i in range(len(train))])))


def datasets(experiment, region, scale=None):
    """(train, val, test, scale) of an experiment. Training on the random patches, validation and test on the
    evaluation patch. scale: what 1 normalised unit is worth (m); for the anomalies, give it to skip its computation."""
    inputs, sst = EXPERIMENTS[experiment]["inputs"], EXPERIMENTS[experiment]["model"] == "ssh_sst"
    if inputs == "one_nadir":
        train, val, test = (examples(region, p, s, sst) for p, s in (("train", "train"), ("eval", "val"), ("eval", "test")))
        return train, val, test, STD_SSH
    if inputs == "two_nadirs":
        train, val, test = (TwoNadirDataset(region, p, s, sst) for p, s in (("train", "train"), ("eval", "val"), ("eval", "test")))
        assert val.available.all() and test.available.all(), "2-nadir inputs missing for validation or test"
        return Subset(train, np.flatnonzero(train.available)), val, test, STD_SSH
    scale = scale or anomaly_scale(region)
    train, val, test = (AnomalyDataset(region, p, s, scale) for p, s in (("train", "train"), ("eval", "val"), ("eval", "test")))
    return train, val, test, scale


def loader(ds):
    """DataLoader used to evaluate (validation, test)."""
    return DataLoader(ds, batch_size=8, num_workers=4)


# ---------- model, evaluation, training ----------
def load_model(name, weights=None):
    """NeurOST "ssh" or "ssh_sst", in evaluation mode. weights: file of weights (default: original NeurOST)."""
    model_class, channels = (SimVP_Model_no_skip_sst, 2) if name == "ssh_sst" else (SimVP_Model_no_skip, 1)
    model = model_class(in_shape=(N_DAYS, channels, N, N), model_type="gsta", hid_S=8, hid_T=128, drop=0.2,
                        drop_path=0.15).to(device)
    state = torch.load(weights or WEIGHTS[name], map_location=device, weights_only=False)
    state = state.get("model_state_dict", state)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return model.eval()


def rmse_cm(model, data_loader, scale=STD_SSH):
    """RMSE (cm) over all the KaRIn points of the day of the pass. scale: what 1 normalised unit is worth (m)."""
    model.eval()
    squared_error, n = 0.0, 0
    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            target = y[:, DAY]
            real = target[..., 2] != 0
            predicted = interpolate_values(model(x)[:, DAY], target[..., :2])
            squared_error += (((predicted - target[..., 2]) ** 2) * real).sum().item()
            n += real.sum().item()
    return 100 * scale * np.sqrt(squared_error / n)


def set_train_mode(model):
    """Dropout on, BatchNorm frozen (with batches of 4 examples, free BatchNorm forget what NeurOST learnt)."""
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


def train(model_name, train_set, val_loader, test_loader, seed, scale=STD_SSH, batch_size=BATCH_SIZE,
          lr=LEARNING_RATE):
    """Start from the original NeurOST weights, N_STEPS steps, validation every VAL_EVERY steps. Keep the weights of
    the best validation step, then evaluate the test set once. Returns (results, best weights).
    batch_size, lr: BATCH_SIZE and LEARNING_RATE for every experiment of the report; other values are tests."""
    torch.manual_seed(seed)
    model = load_model(model_name)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    batches = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4)
    val_rmse = [rmse_cm(model, val_loader, scale)]          # step 0 = before training
    best, best_weights = val_rmse[0], {k: v.clone() for k, v in model.state_dict().items()}
    step, loss_sum, train_loss = 0, 0.0, []
    set_train_mode(model)
    while step < N_STEPS:
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = torch_tracked_mse_interp(model(x)[:, DAY:DAY + 1], y[:, DAY:DAY + 1])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            step += 1
            if step % VAL_EVERY == 0:
                train_loss.append(loss_sum / VAL_EVERY)      # mean training loss over the last 100 steps
                loss_sum = 0.0
                val_rmse.append(rmse_cm(model, val_loader, scale))
                print(f"step {step:4d} | loss {train_loss[-1]:.4f} | validation {val_rmse[-1]:.3f} cm", flush=True)
                if val_rmse[-1] < best:
                    best, best_weights = val_rmse[-1], {k: t.clone() for k, t in model.state_dict().items()}
                set_train_mode(model)
            if step >= N_STEPS:
                break
    model.load_state_dict(best_weights)
    return {"train_loss": train_loss, "val_rmse": val_rmse, "best_val": best,
            "best_step": int(np.argmin(val_rmse)) * VAL_EVERY, "test": rmse_cm(model, test_loader, scale)}, best_weights
