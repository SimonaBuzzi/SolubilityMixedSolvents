"""Pretrain the mixture Chemprop model on COSMO-RS data (table from build_pretrain_data.py), before fine-tuning on logS.

    python pretrain_multitask.py --arm all --seed 0 --gpu 0    # ln gamma, dGsolv and dHsolv
    python pretrain_multitask.py --arm GH --seed 0 --gpu 0     # dGsolv and dHsolv

Both arms use the same network as the solubility model (with 3 or 2 outputs), the same validation solutes (5% of the
solutes in the table) and the same input scaling. Each task is standardized separately and missing labels are left
out of the loss, so a row only counts for the tasks it has a label for.
Writes <out>/<arm>/seed<k>/model.pt, the training log and val_mae.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightning import pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
import molpool_mix as mm  # noqa: E402

torch.set_float32_matmul_precision("high")
ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "public_data/pretrain/pretrain_multitask.parquet"
TASKS = {"all": ("lngamma", "dGsolv", "dHsolv"), "GH": ("dGsolv", "dHsolv")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=list(TASKS), default="all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--max_epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--out", default=str(ROOT / "runs/pretrain"))
    args = p.parse_args()
    tasks = list(TASKS[args.arm])
    out = Path(args.out) / args.arm / f"seed{args.seed}"
    if (out / "model.pt").exists():
        print("already done:", out)
        return
    for f in out.glob("best*.ckpt"):
        f.unlink()
    pl.seed_everything(args.seed, workers=True)

    df = pd.read_parquet(TABLE)
    # validation solutes and the X_d scaler come from the whole table, so they are the same for both arms
    # (the dG/dH rows alone are all at x_solute = 0 and 298.15 K)
    rng = np.random.default_rng(12345)
    solutes = np.sort(df.solute.unique())
    val_solutes = rng.choice(solutes, int(round(0.05 * len(solutes))), replace=False)
    train_all = df[~df.solute.isin(val_solutes)]
    xd = np.column_stack([train_all.x_solute.values, train_all["T"].values])
    xd_mean, xd_std = xd.mean(0), xd.std(0)
    del train_all, xd

    df = df[df[tasks].notna().any(axis=1)].reset_index(drop=True)
    is_val = df.solute.isin(val_solutes).values
    tr, va = df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)
    y_mean, y_std = tr[tasks].mean().values, tr[tasks].std().values
    print(f"{args.arm} seed {args.seed}: train {len(tr)} rows / {tr.solute.nunique()} solutes, "
          f"val {len(va)} / {va.solute.nunique()}")

    t0 = time.time()
    dsets = [mm.build_dataset(d, ycols=tasks) for d in (tr, va)]
    for d in dsets:
        d.datasets[0].Y = (d.datasets[0]._Y - y_mean) / y_std
        d.datasets[0].X_d = (d.datasets[0]._X_d - xd_mean) / xd_std
    kw = dict(collate_fn=mm.collate_mixture, num_workers=6, persistent_workers=True)
    train_loader = DataLoader(dsets[0], batch_size=args.batch_size, shuffle=True, **kw)
    val_loader = DataLoader(dsets[1], batch_size=2048, shuffle=False, **kw)

    model = mm.build_model(y_mean, y_std, xd_mean, xd_std, n_tasks=len(tasks))
    out.mkdir(parents=True, exist_ok=True)
    ckpt = ModelCheckpoint(dirpath=out, filename="best", monitor="val_loss", mode="min", save_top_k=1)
    trainer = pl.Trainer(logger=pl.loggers.CSVLogger(out, name="log"), accelerator="gpu", devices=[args.gpu],
                         max_epochs=args.max_epochs, enable_progress_bar=False,
                         callbacks=[ckpt, EarlyStopping("val_loss", patience=args.patience, mode="min")])
    trainer.fit(model, train_loader, val_loader)
    sd = torch.load(ckpt.best_model_path, map_location="cpu", weights_only=False)["state_dict"]
    torch.save({"state_dict": sd, "tasks": tuple(tasks), "arm": args.arm, "seed": args.seed, "y_mean": y_mean,
                "y_std": y_std, "xd_mean": xd_mean, "xd_std": xd_std, "best_val_loss": float(ckpt.best_model_score),
                "epochs": trainer.current_epoch, "n_train": len(tr), "n_val": len(va),
                "minutes": (time.time() - t0) / 60}, out / "model.pt")
    Path(ckpt.best_model_path).unlink()

    # validation MAE per task, in the original units
    model.load_state_dict(sd)
    model.eval().to(f"cuda:{args.gpu}")
    preds = []
    with torch.no_grad():
        for b in DataLoader(mm.build_dataset(va, ycols=tasks), batch_size=2048, collate_fn=mm.collate_mixture,
                            num_workers=6):
            for bmg in b.bmgs:
                bmg.to(f"cuda:{args.gpu}")
            preds.append(model(b.bmgs, b.V_ds, b.X_d.to(f"cuda:{args.gpu}")).cpu().numpy())
    P = np.concatenate(preds)
    mae = {t: float(np.nanmean(np.abs(P[:, i] - va[t].values))) for i, t in enumerate(tasks)}
    pd.Series(mae).to_csv(out / "val_mae.csv", header=["MAE"])
    print("validation MAE (dG, dH in kcal/mol):", {k: round(v, 3) for k, v in mae.items()})


if __name__ == "__main__":
    main()
