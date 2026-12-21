"""Build the COSMO-RS pretraining table (ln gamma, dGsolv, dHsolv in solvent mixtures) from public data.

Sources (downloaded into ../public_data):
  ln gamma  gamma_QM_DB.csv from FusionCycle (Zenodo 10.5281/zenodo.16275416): solutes in single solvents, finite x, T
            SolvGNN (github.com/zavalab/ML, Qin et al., Digital Discovery 2023): every component of binary and
            ternary mixtures, 298.15 K
  dG, dH    MixSolvGH-QM.csv from MolPool (Zenodo 10.5281/zenodo.15587866): infinite dilution in single and binary
            solvents, 298.15 K

Columns: solute, solv1, solv2, frac1 (mole fraction of solv1 in the solvent; a pure solvent has solv2 = solv1 and
frac1 = 1), x_solute, T, lngamma, dGsolv, dHsolv (NaN where there is no label), source.
For the mixture data each component in turn is the "solute" and the other components, renormalized, are the solvent.

    python build_pretrain_data.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
PUB = Path(__file__).resolve().parents[1] / "public_data"
OUT = PUB / "pretrain/pretrain_multitask.parquet"


def canon_map(identifiers):
    """InChI or SMILES -> canonical SMILES. None for unparsable, multi-fragment or charged molecules."""
    out = {}
    for s in pd.unique(pd.Series(list(identifiers)).dropna()):
        mol = Chem.MolFromInchi(s) if str(s).startswith("InChI") else Chem.MolFromSmiles(s)
        ok = mol is not None and "." not in Chem.MolToSmiles(mol) and Chem.GetFormalCharge(mol) == 0
        out[s] = Chem.MolToSmiles(mol) if ok else None
    return out


def frame(solute, solv1, solv2, frac1, x_solute, T, lngamma=np.nan, dG=np.nan, dH=np.nan, source=""):
    n = len(solute)
    return pd.DataFrame(dict(solute=solute, solv1=solv1, solv2=solv2, frac1=frac1, x_solute=x_solute, T=T,
                             lngamma=lngamma, dGsolv=dG, dHsolv=dH, source=[source] * n))


def gamma_qm_db():
    g = pd.read_csv(PUB / "fusioncycle_zenodo_16275416/activity_coefficients/gamma_QM_DB.csv")
    return frame(g.solute_smiles.values, g.solvent_smiles.values, g.solvent_smiles.values, 1.0, g.x.values, g["T"].values,
                 lngamma=g.lngamma_cosmo.values, source="gamma_QM_DB")


def solvgnn():
    b = pd.read_csv(PUB / "solvgnn_zavalab/output_binary_with_inf_all.csv", low_memory=False)
    t = pd.read_csv(PUB / "solvgnn_zavalab/output_ternary_all.csv", low_memory=False)
    parts = []
    for i, j in [(1, 2), (2, 1)]:  # component i in component j
        si, sj = b[f"solv{i}_smiles"].values, b[f"solv{j}_smiles"].values
        parts.append(frame(si, sj, sj, 1.0, b[f"solv{i}_x"].values, 298.15, lngamma=b[f"solv{i}_gamma"].values,
                           source="SolvGNN_binary"))
    for i, j, k in [(1, 2, 3), (2, 1, 3), (3, 1, 2)]:  # component i in the j + k solvent
        xj, xk = t[f"solv{j}_x"].values, t[f"solv{k}_x"].values
        parts.append(frame(t[f"solv{i}_smiles"].values, t[f"solv{j}_smiles"].values, t[f"solv{k}_smiles"].values,
                           xj / (xj + xk), t[f"solv{i}_x"].values, 298.15, lngamma=t[f"solv{i}_gamma"].values,
                           source="SolvGNN_ternary"))
    return pd.concat(parts, ignore_index=True)


def mixsolvgh():
    m = pd.read_csv(PUB / "molpool_zenodo_15587866/data/Data/MixSolvGH-QM.csv")
    pure = m.inchi_solvent2.isna()
    solv2 = np.where(pure, m.inchi_solvent1, m.inchi_solvent2)
    frac1 = np.where(pure, 1.0, m.frac_solvent1.fillna(1.0))
    return frame(m.inchi_solute.values, m.inchi_solvent1.values, solv2, frac1, 0.0, 298.15,
                 dG=m["Gsolv (kcal/mol)"].values, dH=m["Hsolv (kcal/mol)"].values, source="MixSolvGH-QM")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max_abs_lngamma", type=float, default=20.0,
                   help="drop the few points with |ln gamma| above this")
    a = p.parse_args()
    df = pd.concat([gamma_qm_db(), solvgnn(), mixsolvgh()], ignore_index=True)
    n0 = df.groupby("source").size()
    cmap = canon_map(pd.concat([df.solute, df.solv1, df.solv2]))
    for c in ("solute", "solv1", "solv2"):
        df[c] = df[c].map(cmap)
    df = df.dropna(subset=["solute", "solv1", "solv2"])
    df = df[~(df.lngamma.abs() > a.max_abs_lngamma)]
    df = df.reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    n1 = df.groupby("source").size()
    print(pd.DataFrame({"raw": n0, "kept": n1}).to_string())
    print(f"total {len(df)} rows; unique solutes {df.solute.nunique()}, unique solvents {pd.unique(df[['solv1', 'solv2']].values.ravel()).size}")
    print("labels per task:", {t: int(df[t].notna().sum()) for t in ("lngamma", "dGsolv", "dHsolv")})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
