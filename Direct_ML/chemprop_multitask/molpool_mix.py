"""Mixture Chemprop model (MolPool mixture-MPNN, chemprop 2.2) and the functions to train it and predict logS.

This is the architecture of the Direct-ML Chemprop model in the manuscript and of the FusionCycle-mix gamma model:
a D-MPNN for the solute, one D-MPNN shared by all solvents, a mixture message-passing layer between the components,
a mole-fraction weighted sum over the solvents, and an FFN on [solute | solvent | x_solute, T].
The model classes are the ones used to train the gamma model, so its checkpoints load as they are.
"""
import logging
import pickle
import time
import types
from abc import abstractmethod
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Iterable, NamedTuple, Sequence

import numpy as np
import pandas as pd
import rdkit.Chem as Chem
import torch
from lightning import pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.core.mixins import HyperparametersMixin
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from chemprop.conf import DEFAULT_HIDDEN_DIM
from chemprop.data.collate import BatchMolGraph, collate_batch
from chemprop.data.datapoints import MoleculeDatapoint
from chemprop.data.datasets import Datum, MoleculeDataset, MulticomponentDataset, ReactionDataset
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.models import MulticomponentMPNN
from chemprop.nn.agg import Aggregation, MeanAggregation
from chemprop.nn.hparams import HasHParams
from chemprop.nn.message_passing import BondMessagePassing, MessagePassing
from chemprop.nn.metrics import ChempropMetric
from chemprop.nn.predictors import Predictor, RegressionFFN
from chemprop.nn.transforms import ScaleTransform, UnscaleTransform
from chemprop.nn.utils import Activation, get_activation_function

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------------------------------
# Data classes for mixture components (a solvent graph carries its mole fraction w_fp)
# ---------------------------------------------------------------------------------------------------------------------

class ComponentMolGraph(NamedTuple):
    V: np.ndarray
    E: np.ndarray
    edge_index: np.ndarray
    rev_edge_index: np.ndarray
    w_fp: float = 1.0  # weight of the component's fingerprint in the mixture


class ComponentDatum(NamedTuple):
    mg: ComponentMolGraph
    V_d: np.ndarray | None
    x_d: np.ndarray | None
    y: np.ndarray | None
    weight: float
    lt_mask: np.ndarray | None
    gt_mask: np.ndarray | None


@dataclass(repr=False, eq=False, slots=True)
class BatchComponentMolGraph(BatchMolGraph):
    mgs: InitVar[Sequence[ComponentMolGraph]]
    w_fps: Tensor = field(init=False)
    __is_empty: bool = field(init=False)

    def __post_init__(self, mgs):
        self._BatchMolGraph__size = len(mgs)
        self.__is_empty = True
        Vs, Es, edge_indexes, rev_edge_indexes, batch_indexes, w_fps = [], [], [], [], [], []
        num_nodes = num_edges = 0
        for i, mg in enumerate(mgs):
            if mg is None:
                continue
            Vs.append(mg.V)
            Es.append(mg.E)
            edge_indexes.append(mg.edge_index + num_nodes)
            rev_edge_indexes.append(mg.rev_edge_index + num_edges)
            batch_indexes.append([i] * len(mg.V))
            w_fps.append(mg.w_fp)
            num_nodes += mg.V.shape[0]
            num_edges += mg.edge_index.shape[1]

        self.V = torch.from_numpy(np.concatenate(Vs)).float() if Vs else None
        self.E = torch.from_numpy(np.concatenate(Es)).float() if Es else None
        self.edge_index = torch.from_numpy(np.hstack(edge_indexes)).long() if edge_indexes else None
        self.rev_edge_index = torch.from_numpy(np.concatenate(rev_edge_indexes)).long() if rev_edge_indexes else None
        self.batch = torch.tensor(np.concatenate(batch_indexes)).long() if batch_indexes else None
        self.w_fps = torch.from_numpy(np.array(w_fps)).float() if w_fps else None
        if Vs:
            self.__is_empty = False

    def to(self, device: str | torch.device):
        if not self.is_empty():
            super(BatchComponentMolGraph, self).to(device)
            self.w_fps = self.w_fps.to(device)

    def is_empty(self) -> bool:
        return self.__is_empty


class BatchComponentDatum(NamedTuple):
    bmg: BatchComponentMolGraph
    V_d: Tensor | None
    X_d: Tensor | None
    Y: Tensor | None
    w: Tensor
    lt_mask: Tensor | None
    gt_mask: Tensor | None


class MixtureBatch(NamedTuple):
    bmgs: list[BatchMolGraph | BatchComponentMolGraph]
    V_ds: list[Tensor | None]
    X_d: Tensor | None
    Y: Tensor | None
    w: Tensor
    lt_mask: Tensor | None
    gt_mask: Tensor | None


def collate_component(batch: Iterable[Datum]) -> BatchComponentDatum:
    mgs, V_ds, x_ds, ys, weights, lt_masks, gt_masks = zip(*batch)
    return BatchComponentDatum(
        BatchComponentMolGraph(mgs),
        None if V_ds[0] is None else torch.from_numpy(np.concatenate(V_ds)).float(),
        None if x_ds[0] is None else torch.from_numpy(np.array(x_ds)).float(),
        None if ys[0] is None else torch.from_numpy(np.array(ys)).float(),
        torch.tensor(weights, dtype=torch.float).unsqueeze(1),
        None if lt_masks[0] is None else torch.from_numpy(np.array(lt_masks)),
        None if gt_masks[0] is None else torch.from_numpy(np.array(gt_masks)),
    )


def collate_mixture(batches: Iterable[Iterable[ComponentDatum | Datum]]) -> MixtureBatch:
    tbs = [collate_batch(batch) if isinstance(batch[0], Datum) else collate_component(batch)
           for batch in zip(*batches)]
    return MixtureBatch([tb.bmg for tb in tbs], [tb.V_d for tb in tbs],
                        tbs[0].X_d, tbs[0].Y, tbs[0].w, tbs[0].lt_mask, tbs[0].gt_mask)


@dataclass
class ComponentDatapoint(MoleculeDatapoint):
    w_fp: np.ndarray | None = None


@dataclass
class ComponentDataset(MoleculeDataset, Dataset[ComponentMolGraph]):
    data: list[ComponentDatapoint]

    @property
    def w_fps(self) -> np.ndarray:
        return np.array([d.w_fp for d in self.data])

    def __getitem__(self, idx: int) -> ComponentDatum:
        d = self.data[idx]
        mg = ComponentMolGraph(*self.mg_cache[idx], w_fp=d.w_fp) if d.mol else None
        return ComponentDatum(mg, self.V_ds[idx], self.X_d[idx], self.Y[idx], d.weight, d.lt_mask, d.gt_mask)


@dataclass(repr=False, eq=False)
class MixtureDataset(MulticomponentDataset):
    datasets: list[MoleculeDataset | ReactionDataset | ComponentDataset]

    def __getitem__(self, idx: int) -> list[ComponentDatum | Datum]:
        return [dset[idx] for dset in self.datasets]


# ---------------------------------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------------------------------

class MulticomponentMessagePassing(nn.Module, HasHParams):
    """One D-MPNN block per group of components. Components in the same group share the block."""

    def __init__(self, blocks: Sequence[MessagePassing], groups: Sequence[Sequence[int]], shared: bool = False):
        super().__init__()
        self.hparams = {"cls": self.__class__, "blocks": [block.hparams for block in blocks], "groups": groups,
                        "shared": shared}
        if len(blocks) == 0:
            raise ValueError("arg 'blocks' was empty!")
        if not shared and len(blocks) != len(groups):
            raise ValueError(f"need one block per group, got {len(groups)} groups and {len(blocks)} blocks")
        self.groups = groups
        self.shared = shared
        self.blocks = nn.ModuleList()
        if shared:
            self.blocks.extend([blocks[0]] * len(groups))
        else:
            for g_idx, g in enumerate(groups):
                self.blocks.extend([blocks[g_idx]] * len(g))

    def __len__(self) -> int:
        return len(self.blocks)

    @property
    def output_dim(self) -> int:
        return sum(block.output_dim for block in self.blocks)

    def forward(self, bmgs: Iterable[BatchMolGraph], V_ds: Iterable[Tensor | None]) -> list[Tensor]:
        if V_ds is None:
            return [block(bmg) for block, bmg in zip(self.blocks, bmgs)]
        return [block(bmg, V_d) for block, bmg, V_d in zip(self.blocks, bmgs, V_ds)]


class MixtureMessagePassing(nn.Module, HyperparametersMixin):
    """Message passing between the molecules of a mixture (fully connected graph, no self-loops):
    h0 = W_i x,  m = sum over the other molecules of W_h h,  h = relu(h0 + m), repeated `depth` times."""

    def __init__(self, d_v: int = DEFAULT_HIDDEN_DIM, d_e: int | None = None, d_h: int = DEFAULT_HIDDEN_DIM,
                 d_vd: int | None = None, bias: bool = False, depth: int = 1,
                 activation: str | Activation = Activation.RELU):
        super().__init__()
        self.save_hyperparameters()
        self.hparams["cls"] = self.__class__
        self.depth = depth
        self.tau = get_activation_function(activation)
        self.W_i = nn.Linear(d_v, d_h, bias)
        self.W_h = nn.Linear(d_h, d_h, bias)
        self.W_o = None
        self.W_d = None

    def message(self, H: Tensor):
        H = torch.transpose(H, 0, 1)  # b x n x d
        M = self.W_h(H.unsqueeze(2).expand(-1, -1, H.size(1), -1))  # b x n x n x d
        mask = ~torch.eye(H.size(1), dtype=bool, device=H.device).unsqueeze(0)
        M = (M * mask.unsqueeze(-1)).sum(dim=1)
        return torch.transpose(M, 0, 1)  # n x b x d

    def forward(self, V: list[Tensor]):
        H_0 = self.W_i(torch.stack(V))
        H = self.tau(H_0)
        for _ in range(self.depth):
            H = self.tau(H_0 + self.message(H))
        return list(H)


class MixtureAggregation(nn.Module, HasHParams):
    output_dim: int

    def __init__(self, graph_agg: Aggregation, groups: Sequence[Sequence[int]], fp_dims: Sequence[int],
                 mixmp: MixtureMessagePassing | None, *args, **kwargs):
        super().__init__()
        self.hparams = {"cls": self.__class__, "groups": groups, "fp_dims": fp_dims}
        self.graph_agg = graph_agg
        self.groups = groups
        self.fp_dims = fp_dims
        self.mixmp = mixmp

    @abstractmethod
    def forward(self, Hs: list[Tensor], bmgs: list[BatchComponentMolGraph | BatchMolGraph]) -> Tensor:
        pass

    def mol_forward(self, H_vs, bmgs):
        # atom -> molecule embeddings for each component, with the mixture weights and batch indices
        Hs, w_fps, Hs_batch = [], [], []
        for H_v, bmg in zip(H_vs, bmgs):
            if bmg.batch is None:
                Hs.append(None); w_fps.append(None); Hs_batch.append(None)
                continue
            Hs.append(self.graph_agg(H_v, torch.unique(bmg.batch, return_inverse=True)[1]))
            w_fps.append(bmg.w_fps if isinstance(bmg, BatchComponentMolGraph) else None)
            Hs_batch.append(torch.unique(bmg.batch))
        return Hs, w_fps, Hs_batch

    def complete_sparse_batch(self, Hs, w_fps, Hs_batch):
        # not every mixture has every component: pad the missing ones with zeros
        Hs = self._complete(Hs, Hs_batch, self.fp_dims)
        if not all(f is None for f in w_fps):
            w_fps = self._complete(w_fps, Hs_batch, [None] * len(Hs_batch))
        return Hs, w_fps, Hs_batch

    def _complete(self, Hs, Hs_batch, dims):
        batch_size = max(b.max().item() for b in Hs_batch if b is not None)
        device = next(H.device for H in Hs if H is not None)
        out = []
        for H, H_batch, dim in zip(Hs, Hs_batch, dims):
            shape = (batch_size + 1, dim) if dim else (batch_size + 1,)
            full = torch.zeros(shape, dtype=torch.float32, device=device)
            if H is not None and H_batch is not None:
                full[H_batch] = H
            out.append(full)
        return out


class WeightedSumAggregation(MixtureAggregation):
    """Components in one group are summed with their mole fractions; groups are concatenated."""

    @property
    def output_dim(self) -> int:
        return sum(self.fp_dims[group[0]] for group in self.groups)

    def forward(self, H_vs, bmgs) -> Tensor:
        Hs, w_fps, Hs_batch = self.mol_forward(H_vs, bmgs)
        Hs, w_fps, Hs_batch = self.complete_sparse_batch(Hs, w_fps, Hs_batch)
        if self.mixmp is not None:
            Hs = self.mixmp(Hs)
        combined = []
        for group in self.groups:
            if len(group) == 1:
                combined.append(Hs[group[0]])
            else:
                H = torch.stack([Hs[i] for i in group])  # n x b x d
                w = torch.stack([w_fps[i] for i in group])  # n x b
                combined.append(torch.einsum("nb,nbd->bd", w, H))
        return torch.cat(combined, 1)


class MixtureMPNN(MulticomponentMPNN):
    def __init__(self, message_passing: MulticomponentMessagePassing, agg: Aggregation, predictor: Predictor,
                 batch_norm: bool = False, metrics: Iterable[ChempropMetric] | None = None, warmup_epochs: int = 2,
                 init_lr: float = 1e-4, max_lr: float = 1e-3, final_lr: float = 1e-4,
                 X_d_transform: ScaleTransform | None = None):
        super().__init__(message_passing, agg, predictor, batch_norm, metrics, warmup_epochs, init_lr, max_lr,
                         final_lr, X_d_transform)

    def fingerprint(self, bmgs, V_ds, X_d=None) -> Tensor:
        H = self.bn(self.agg(self.message_passing(bmgs, V_ds), bmgs))
        return H if X_d is None else torch.cat((H, self.X_d_transform(X_d)), 1)


def build_model(y_mean=0.0, y_std=1.0, xd_mean=(0.0, 298.15), xd_std=(1.0, 50.0), n_tasks=1, n_solvents=2):
    """Solute block + solvent block (shared by all solvents), d_h 300, depth 3; mixture message passing; FFN with one
    hidden layer of 300. Extra inputs X_d = [x_solute, T]. With n_solvents=3 the network takes ternary solvents and
    has the same weights as the binary one (see load_weights)."""
    groups = [[0], list(range(1, n_solvents + 1))]
    mp = MulticomponentMessagePassing(blocks=[BondMessagePassing(), BondMessagePassing()], groups=groups)
    d = mp.blocks[0].output_dim
    agg = WeightedSumAggregation(graph_agg=MeanAggregation(), groups=groups, fp_dims=[d] * (n_solvents + 1),
                                 mixmp=MixtureMessagePassing(d_v=d, d_h=d, depth=1))
    out_scaler = UnscaleTransform(np.atleast_1d(y_mean).astype(float), np.atleast_1d(y_std).astype(float))
    ffn = RegressionFFN(n_tasks=n_tasks, input_dim=agg.output_dim + 2, output_transform=out_scaler)
    return MixtureMPNN(mp, agg, ffn, X_d_transform=ScaleTransform(np.array(xd_mean), np.array(xd_std)))


def load_weights(model, state_dict):
    """Load a state_dict saved from the binary-solvent network. The state_dict lists the shared solvent block once
    per solvent (blocks.1, blocks.2); a third solvent gets the same weights."""
    sd = dict(state_dict)
    n_blocks = len(model.message_passing.blocks)
    for k, v in state_dict.items():
        if k.startswith("message_passing.blocks.1."):
            for i in range(3, n_blocks):
                sd[k.replace("blocks.1.", f"blocks.{i}.", 1)] = v
    model.load_state_dict(sd)


def load_checkpoint(path):
    """torch.load that also works for checkpoints pickled from a notebook (classes defined in __main__ are replaced
    by plain objects that keep their attributes, e.g. the scikit-learn scaler's mean_ and scale_)."""
    class Stub:
        def __init__(self, *args, **kwargs):
            pass

        def __setstate__(self, state):
            if isinstance(state, dict):
                self.__dict__.update(state)

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "__main__":
                return type(name, (Stub,), {})
            return super().find_class(module, name)

    pickle_module = types.SimpleNamespace(Unpickler=Unpickler, load=lambda f, **kw: Unpickler(f, **kw).load(),
                                          __name__="pickle")
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=pickle_module)


# ---------------------------------------------------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------------------------------------------------

FEATURIZER = SimpleMoleculeMolGraphFeaturizer()
_mols, _graphs = {}, {}


def get_mol(smi):
    if smi not in _mols:
        _mols[smi] = Chem.MolFromSmiles(smi)
    return _mols[smi]


def get_graph(smi):
    if smi not in _graphs:
        _graphs[smi] = FEATURIZER(get_mol(smi))
    return _graphs[smi]


class GraphLookup:
    """Molecular graphs per row, featurized once per unique SMILES (the datasets have ~10^6 rows but few molecules)."""

    def __init__(self, smiles):
        self.smiles = list(smiles)
        self.graphs = {s: get_graph(s) for s in set(self.smiles)}

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        return self.graphs[self.smiles[idx]]


def solvent_columns(df):
    return [c for c in ("solv1", "solv2", "solv3") if c in df]


def solvent_fractions(df):
    """Mole fractions of the solvents in the solute-free solvent. Binary: frac1 and 1 - frac1 (a pure solvent is
    solv1 with frac1 = 1). Ternary: frac1, frac2 and 1 - frac1 - frac2."""
    f1 = df["frac1"].values.astype(float)
    if "solv3" not in df:
        return np.column_stack([f1, 1 - f1])
    f2 = df["frac2"].values.astype(float)
    return np.column_stack([f1, f2, 1 - f1 - f2])


def build_dataset(df, with_y=True, ycols=("y",)):
    """Dataset for a frame with columns solute, solv1, solv2 (, solv3), frac1 (, frac2), T and the target columns.
    X_d = [x_solute, T]. x_solute is 0 (infinite dilution) unless the frame has an x_solute column."""
    ys = df[list(ycols)].values.astype(float) if with_y else [None] * len(df)
    x_solute = df["x_solute"].values if "x_solute" in df else np.zeros(len(df))
    xd = np.column_stack([x_solute, df["T"].values]).astype(float)
    solv_cols, w = solvent_columns(df), solvent_fractions(df)
    solute = MoleculeDataset([MoleculeDatapoint(get_mol(s), y, x_d=x) for s, y, x in zip(df["solute"], ys, xd)],
                             FEATURIZER)
    solvents = [ComponentDataset([ComponentDatapoint(get_mol(s), w_fp=f) for s, f in zip(df[c], w[:, i])], FEATURIZER)
                for i, c in enumerate(solv_cols)]
    for dset, col in zip([solute] + solvents, ["solute"] + solv_cols):
        dset.mg_cache = GraphLookup(df[col].values)
    return MixtureDataset([solute] + solvents)


# ---------------------------------------------------------------------------------------------------------------------
# Fine-tuning on logS and prediction
# ---------------------------------------------------------------------------------------------------------------------

def make_model(y_mean, y_std, pretrained=None, xd_scaler=None):
    """Model for logS. `pretrained` is a state_dict to start from: all its weights are copied, except the output layer
    when the pretrained network has more than one output (the multitask networks get a new output layer). The input
    (X_d) scaler comes from the pretrained network, or from `xd_scaler` = (mean, std). The output scaler is fit to logS."""
    if pretrained is not None:
        xd_scaler = (pretrained["X_d_transform.mean"].flatten().tolist(),
                     pretrained["X_d_transform.scale"].flatten().tolist())
    model = build_model(y_mean, y_std, *(xd_scaler or ((0.0, 298.15), (1.0, 50.0))))
    if pretrained is not None:
        skip = ["predictor.output_transform", "predictor.criterion", "metrics."]
        if pretrained["predictor.ffn.1.2.weight"].shape[0] != 1:
            skip.append("predictor.ffn.1.2.")
        sd = {k: v for k, v in pretrained.items() if not k.startswith(tuple(skip))}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected and all(k.startswith(tuple(skip)) for k in missing), (missing, unexpected)
    return model


def finetune(train_df, val_df, out_dir, pretrained=None, xd_scaler=None, seed=0, max_epochs=100, patience=15,
             batch_size=256, max_lr=1e-3, gpu=0, num_workers=4):
    """Train on logS (all weights trainable). Noam schedule max_lr/10 -> max_lr -> max_lr/10 with 2 warm-up epochs,
    MSE loss, early stopping on the validation loss; the best epoch is kept. Saves out_dir/model.pt."""
    pl.seed_everything(seed, workers=True)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y_mean, y_std = float(train_df["y"].mean()), float(train_df["y"].std())
    model = make_model(y_mean, y_std, pretrained, xd_scaler)
    model.init_lr, model.max_lr, model.final_lr = max_lr / 10, max_lr, max_lr / 10

    tr, va = build_dataset(train_df), build_dataset(val_df)
    # chemprop only applies the X_d scaler at predict time, so targets and X_d are scaled here for training
    xd_mean, xd_std = model.X_d_transform.mean.numpy(), model.X_d_transform.scale.numpy()
    for d in (tr, va):
        d.datasets[0].Y = (d.datasets[0]._Y - y_mean) / y_std
        d.datasets[0].X_d = (d.datasets[0]._X_d - xd_mean) / xd_std
    kw = dict(collate_fn=collate_mixture, num_workers=num_workers, persistent_workers=num_workers > 0)
    train_loader = DataLoader(tr, batch_size=batch_size, shuffle=True, **kw)
    val_loader = DataLoader(va, batch_size=2048, shuffle=False, **kw)

    ckpt = ModelCheckpoint(dirpath=out_dir, filename="best", monitor="val_loss", mode="min", save_top_k=1)
    trainer = pl.Trainer(logger=pl.loggers.CSVLogger(out_dir, name="log"), accelerator="gpu", devices=[gpu],
                         max_epochs=max_epochs, enable_progress_bar=False,
                         callbacks=[ckpt, EarlyStopping("val_loss", patience=patience, mode="min")])
    t0 = time.time()
    trainer.fit(model, train_loader, val_loader)
    sd = torch.load(ckpt.best_model_path, map_location="cpu", weights_only=False)["state_dict"]
    Path(ckpt.best_model_path).unlink()
    torch.save({"state_dict": sd, "y_mean": y_mean, "y_scale": y_std, "seed": seed,
                "best_val_loss": float(ckpt.best_model_score), "epochs": trainer.current_epoch,
                "train_minutes": (time.time() - t0) / 60}, out_dir / "model.pt")
    return out_dir / "model.pt"


@torch.no_grad()
def predict(model_pt, df, device="cuda", batch_size=2048, num_workers=4):
    """logS (mol/L) for a frame with solute, solv1, solv2, frac1, T (ternary: also solv3 and frac2)."""
    d = torch.load(model_pt, map_location="cpu", weights_only=False)
    model = build_model(d["y_mean"], d["y_scale"], n_solvents=len(solvent_columns(df)))
    load_weights(model, d["state_dict"])
    model.eval().to(device)
    loader = DataLoader(build_dataset(df, with_y=False), batch_size=batch_size, shuffle=False,
                        collate_fn=collate_mixture, num_workers=num_workers)
    preds = []
    for b in loader:
        for bmg in b.bmgs:
            bmg.to(device)
        preds.append(model(b.bmgs, b.V_ds, b.X_d.to(device)).cpu().numpy().ravel())
    return np.concatenate(preds)
