"""Predict log10 solubility (mol/L) with one of the 5-model ensembles in Weights/.

    python predict.py --model_dir ../Weights/Chemprop_gamma_dGdH_pretrain/segmented --input systems.csv --output preds.csv

Input CSV columns:
    solute_smiles, solvent1_smiles, temperature (K)
    solvent2_smiles   optional, leave empty for a pure solvent
    frac_solvent1     optional, mole fraction of solvent 1 in the solute-free solvent (default 1)
    solvent3_smiles, frac_solvent2   optional, for ternary solvents (solvent 3 gets 1 - frac_solvent1 - frac_solvent2)
The output has the input columns plus logS_pred (ensemble mean), logS_stdev and logS_pred_model0-4.

Tested with python 3.11, chemprop 2.2.0, torch 2.1.2, lightning 2.5.2, rdkit 2025.03.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import molpool_mix as mm  # noqa: E402

torch.set_float32_matmul_precision("high")


def to_frame(df):
    solv2 = df["solvent2_smiles"] if "solvent2_smiles" in df else pd.Series(np.nan, index=df.index)
    solv2 = solv2.where(solv2.notna() & (solv2.astype(str) != ""), df["solvent1_smiles"])
    frac1 = df["frac_solvent1"].fillna(1.0) if "frac_solvent1" in df else pd.Series(1.0, index=df.index)
    out = pd.DataFrame(dict(solute=df["solute_smiles"].values, solv1=df["solvent1_smiles"].values, solv2=solv2.values,
                            frac1=frac1.astype(float).values, T=df["temperature"].astype(float).values))
    if "solvent3_smiles" in df:
        out["solv3"] = df["solvent3_smiles"].values
        out["frac2"] = df["frac_solvent2"].astype(float).values
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True, help="folder with model_0.pt ... model_4.pt")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    df = pd.read_csv(args.input)
    frame = to_frame(df)
    models = sorted(Path(args.model_dir).glob("model_*.pt"))
    if not models:
        sys.exit(f"no model_*.pt in {args.model_dir}")
    preds = np.array([mm.predict(m, frame, device=args.device, num_workers=0) for m in models])
    for m, pred in zip(models, preds):
        df["logS_pred_" + m.stem.replace("_", "")] = pred
    df["logS_pred"], df["logS_stdev"] = preds.mean(0), preds.std(0)
    df.to_csv(args.output, index=False)
    print(f"wrote {len(df)} predictions ({len(models)} models) to {args.output}")


if __name__ == "__main__":
    main()
