"""Fine-tune the mixture Chemprop model on the Direct-ML logS training data (one split, starting point and seed).

    python run_finetune.py --split segmented --init mtl_all --seed 0 --gpu 0

--init sets the starting weights:
    scratch   random weights (no pretraining)
    gammaQM   pretrained on COSMO-RS ln gamma (the COSMO-RS stage of the FusionCycle-mix gamma model)
    mtl_GH    pretrained on COSMO-RS dGsolv and dHsolv            (pretrain_multitask.py --arm GH)
    mtl_all   pretrained on COSMO-RS ln gamma, dGsolv and dHsolv  (pretrain_multitask.py --arm all)

Seed k starts from pretrained network k, read from <pretrain_dir>/<gammaQM|GH|all>/seed<k>/model.pt.
The pretrained networks in Weights/<model>/pretrained/model_<k>.pt can be copied there.
Writes <out>/<split>/<init>/seed<k>/model.pt and test_predictions.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import molpool_mix as mm  # noqa: E402

torch.set_float32_matmul_precision("high")

ROOT = Path(__file__).resolve().parents[1]
# Solubility_data_files.zip of the manuscript's Zenodo record (10.5281/zenodo.20442237), unzipped
DATA = ROOT / "zenodo_v2/data/Solubility_data_files"
TRAIN_FILES = {"random": DATA / "Data/DirectML_training_data/training_data_random_heldout.csv",
               "segmented": DATA / "Data/DirectML_training_data/training_data_segmented.csv"}
TEST_FILES = {"random": DATA / "Predictions/DirectML/Chemprop/Chemprop_random_heldout_test.csv",
              "segmented": DATA / "Predictions/DirectML/Chemprop/Chemprop_segmented_test.csv"}
# ternary subset of BigMixSolDB
TERNARY_FILE = ROOT / "data_ternary/TernarySolDB_Extendedv4Results.csv"

COLUMNS = {
    "random": dict(solute="solute_smiles_canonical", solv1="solvent_smiles_canonical",
                   solv2="solvent2_smiles_canonical", frac1="molefrac", T="temperature", y="logS_true"),
    "segmented": dict(solute="solute_smiles", solv1="solvent_smiles", solv2="solvent2_smiles",
                      frac1="molefrac", T="temperature", y="logS_true"),
}
PRETRAINED = {"gammaQM": "gammaQM", "mtl_GH": "GH", "mtl_all": "all"}


def read_split_file(path, split):
    d = pd.read_csv(path, low_memory=False)
    d = pd.DataFrame({k: d[v].values for k, v in COLUMNS[split].items()})
    return d.dropna(subset=["y"]).reset_index(drop=True)


def load_split(split, val_frac=0.1, seed=0):
    """train, val, test. Validation is 10% of the training solutes, so no solute is in both train and val."""
    train = read_split_file(TRAIN_FILES[split], split)
    test = read_split_file(TEST_FILES[split], split)
    rng = np.random.default_rng(seed)
    solutes = train["solute"].unique()
    val_solutes = rng.choice(solutes, int(round(val_frac * len(solutes))), replace=False)
    is_val = train["solute"].isin(val_solutes)
    return train[~is_val].reset_index(drop=True), train[is_val].reset_index(drop=True), test


def load_ternary():
    """Ternary-solvent data: solute, solv1-3, frac1, frac2 (mole fractions in the solute-free solvent), T, y = logS,
    plus row_id (row number in the file) and the solute name."""
    d = pd.read_csv(TERNARY_FILE, low_memory=False)
    name = d["Compound Name"].str.lower().replace({"paracetamol": "acetaminophen"})
    return pd.DataFrame(dict(row_id=np.arange(len(d)), solute=d.solute_smiles, solv1=d.solvent1_smiles,
                             solv2=d.solvent2_smiles, solv3=d.solvent3_smiles, frac1=d.molfrac1, frac2=d.molfrac2,
                             T=d["T [K]"], y=d.logS, solute_name=name))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["random", "segmented"], required=True)
    p.add_argument("--init", choices=["scratch", "gammaQM", "mtl_GH", "mtl_all"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--pretrain_dir", default=str(ROOT / "runs/pretrain"))
    p.add_argument("--out", default=str(ROOT / "runs"))
    args = p.parse_args()

    out = Path(args.out) / args.split / args.init / f"seed{args.seed}"
    if (out / "test_predictions.csv").exists():
        print("already done:", out)
        return
    for f in out.glob("best*.ckpt"):  # left over from an interrupted run
        f.unlink()

    # The no-pretraining model uses the input scaling of the ln gamma network with the same seed,
    # so it sees exactly the same inputs as the gammaQM model.
    name = PRETRAINED.get(args.init, "gammaQM")
    ckpt = Path(args.pretrain_dir) / name / f"seed{args.seed}" / "model.pt"
    sd = mm.load_checkpoint(ckpt)["state_dict"]
    if args.init == "scratch":
        pretrained = None
        xd_scaler = (sd["X_d_transform.mean"].flatten().tolist(), sd["X_d_transform.scale"].flatten().tolist())
    else:
        pretrained, xd_scaler = sd, None

    train, val, test = load_split(args.split, seed=args.seed)
    print(f"{args.split} / {args.init} / seed {args.seed}: train {len(train)}, val {len(val)}, test {len(test)}")
    model_pt = mm.finetune(train, val, out, pretrained=pretrained, xd_scaler=xd_scaler, seed=args.seed, gpu=args.gpu)
    test["logS_pred"] = mm.predict(model_pt, test, device=f"cuda:{args.gpu}")
    test.to_csv(out / "test_predictions.csv", index=False)
    print(f"test MAE {np.abs(test.logS_pred - test.y).mean():.3f}")


if __name__ == "__main__":
    main()
