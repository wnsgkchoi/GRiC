"""Deterministic GNN encoders + caching (workspace-internal).

Trains a small GNN per (dataset, seed) and caches three artifacts: the pooled
embedding h, the final prediction, and a 3-fold out-of-fold prediction (the
residual-target source). Determinism is enforced — run with
CUBLAS_WORKSPACE_CONFIG=:4096:8 — so caches reproduce bit-for-bit.

The primary backbone is a 2-layer GCN; the other architectures are used only for
the backbone-robustness analysis (RQ5).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GCNConv, GINConv, SAGEConv, global_mean_pool
from torch_geometric.nn.models import AttentiveFP

from recap.data.datasets import metric_for
from recap.data.loaders import load_labels, load_split
from recap.eval.metrics import task_from_metric
from recap.paths import GNN_CACHE_ROOT

EDGE_DIM = 6  # bond features: 4 one-hot bond types + conjugated + in-ring


@dataclass(frozen=True)
class GnnConfig:
    dataset: str = "caco2_wang"
    seed: int = 0
    cache_version: str = "gcn"
    architecture: str = "gcn"
    hidden_dim: int = 128
    epochs: int = 20
    batch_size: int = 128
    lr: float = 1e-3
    oof_folds: int = 3
    device: str = "cuda:0"
    oof_fold_mode: str = "random"  # "random" | "scaffold" (E7 sensitivity)
    n_layers: int = 2
    n_timesteps: int = 2
    fit_on: str = "train"  # "train" | "trainval" (TDC-style refit on train+valid)
    early_stop: bool = False  # monitor a held-out set, restore best weights (strong-backbone training)
    patience: int = 20


# --- model ------------------------------------------------------------------
class DMPNN(nn.Module):
    """Directed message-passing network (Chemprop-style), PyG-native."""

    def __init__(self, in_dim: int, edge_dim: int, hidden: int, depth: int):
        super().__init__()
        self.depth = depth
        self.W_i = nn.Linear(in_dim + edge_dim, hidden)
        self.W_h = nn.Linear(hidden, hidden)
        self.W_o = nn.Linear(in_dim + hidden, hidden)

    def forward(self, x, edge_index, edge_attr, batch):
        src, dst = edge_index[0], edge_index[1]
        E, N = edge_index.size(1), x.size(0)
        if E == 0:
            h_atom = torch.relu(self.W_o(torch.cat([x, x.new_zeros(N, self.W_h.out_features)], dim=1)))
            return global_mean_pool(h_atom, batch)
        rev = torch.empty(E, dtype=torch.long, device=x.device)
        rev[0::2] = torch.arange(1, E, 2, device=x.device)
        rev[1::2] = torch.arange(0, E, 2, device=x.device)
        h0 = torch.relu(self.W_i(torch.cat([x[src], edge_attr], dim=1)))
        h = h0
        for _ in range(max(self.depth - 1, 1)):
            agg = x.new_zeros(N, h.size(1)).index_add_(0, dst, h)
            m = agg[src] - h[rev]
            h = torch.relu(h0 + self.W_h(m))
        agg = x.new_zeros(N, h.size(1)).index_add_(0, dst, h)
        h_atom = torch.relu(self.W_o(torch.cat([x, agg], dim=1)))
        return global_mean_pool(h_atom, batch)


class MolecularGraphEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, task, architecture, n_layers=2, n_timesteps=2):
        super().__init__()
        architecture = architecture.lower()
        self.task = task
        self.architecture = architecture
        if architecture == "attentivefp":
            self.attfp = AttentiveFP(
                in_channels=in_dim, hidden_channels=hidden_dim, out_channels=1,
                edge_dim=EDGE_DIM, num_layers=n_layers, num_timesteps=n_timesteps, dropout=0.0,
            )
            self._afp_emb: dict = {}
            self.attfp.lin2.register_forward_pre_hook(
                lambda mod, inp: self._afp_emb.__setitem__("h", inp[0]))
        elif architecture == "gine":
            from torch_geometric.nn import GINEConv
            dims = [in_dim] + [hidden_dim] * n_layers
            self.gines = nn.ModuleList([
                GINEConv(nn.Sequential(nn.Linear(dims[i], hidden_dim), nn.ReLU(),
                                       nn.Linear(hidden_dim, hidden_dim)), edge_dim=EDGE_DIM)
                for i in range(n_layers)
            ])
            self.head = nn.Linear(hidden_dim, 1)
        elif architecture == "dmpnn":
            self.dmpnn = DMPNN(in_dim, EDGE_DIM, hidden_dim, depth=n_layers)
            self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                      nn.Linear(hidden_dim, 1))
        else:
            self.conv1 = _make_conv(architecture, in_dim, hidden_dim)
            self.conv2 = _make_conv(architecture, hidden_dim, hidden_dim)
            self.head = nn.Linear(hidden_dim, 1)

    def forward(self, batch):
        if self.architecture == "attentivefp":
            out = self.attfp(batch.x, batch.edge_index, batch.edge_attr, batch.batch).squeeze(-1)
            return out, self._afp_emb["h"]
        if self.architecture == "gine":
            x = batch.x
            for conv in self.gines:
                x = torch.relu(conv(x, batch.edge_index, batch.edge_attr))
            h = global_mean_pool(x, batch.batch)
            return self.head(h).squeeze(-1), h
        if self.architecture == "dmpnn":
            h = self.dmpnn(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            return self.head(h).squeeze(-1), h
        x = torch.relu(self.conv1(batch.x, batch.edge_index))
        x = torch.relu(self.conv2(x, batch.edge_index))
        h = global_mean_pool(x, batch.batch)
        return self.head(h).squeeze(-1), h


def _make_conv(architecture: str, in_dim: int, hidden_dim: int) -> nn.Module:
    if architecture == "gcn":
        return GCNConv(in_dim, hidden_dim)
    if architecture == "gin":
        return GINConv(nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, hidden_dim)))
    if architecture == "gat":
        return GATConv(in_dim, hidden_dim, heads=2, concat=False)
    if architecture == "sage":
        return SAGEConv(in_dim, hidden_dim)
    raise ValueError(f"Unknown GNN architecture: {architecture}")


# --- graph construction -----------------------------------------------------
def _atom_features(atom: Chem.Atom) -> list[float]:
    hyb = atom.GetHybridization()
    return [
        atom.GetAtomicNum() / 100.0,
        atom.GetTotalDegree() / 6.0,
        atom.GetFormalCharge() / 5.0,
        atom.GetTotalNumHs() / 8.0,
        float(atom.GetIsAromatic()),
        atom.GetMass() / 200.0,
        float(hyb == Chem.HybridizationType.SP2),
        float(hyb == Chem.HybridizationType.SP3),
    ]


def _bond_features(bond: Chem.Bond) -> list[float]:
    from rdkit.Chem import BondType as BT
    bt = bond.GetBondType()
    return [
        float(bt == BT.SINGLE), float(bt == BT.DOUBLE),
        float(bt == BT.TRIPLE), float(bt == BT.AROMATIC),
        float(bond.GetIsConjugated()), float(bond.IsInRing()),
    ]


def _mol_to_graph(smiles: str, y: float) -> Data:
    mol = Chem.MolFromSmiles(str(smiles))
    yt = torch.tensor([y], dtype=torch.float32)
    if mol is None:
        return Data(x=torch.zeros((1, 8), dtype=torch.float32),
                    edge_index=torch.empty((2, 0), dtype=torch.long),
                    edge_attr=torch.empty((0, EDGE_DIM), dtype=torch.float32), y=yt)
    x = torch.tensor([_atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)
    edges, edge_feats = [], []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = _bond_features(bond)
        edges.append((a, b)); edge_feats.append(bf)
        edges.append((b, a)); edge_feats.append(bf)
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_feats, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, EDGE_DIM), dtype=torch.float32)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=yt)


# --- training / inference ---------------------------------------------------
def _splitter(y: np.ndarray, task: str, seed: int, n_splits: int):
    if task == "classification" and np.min(np.bincount(y.astype(int))) >= n_splits:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _fit_model(graphs, indices, config: GnnConfig, task: str, val_indices=None) -> MolecularGraphEncoder:
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    model = MolecularGraphEncoder(
        in_dim=graphs[0].x.shape[1], hidden_dim=config.hidden_dim, task=task,
        architecture=config.architecture, n_layers=config.n_layers, n_timesteps=config.n_timesteps,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    loader = DataLoader([graphs[int(i)] for i in indices], batch_size=config.batch_size, shuffle=True)
    loss_fn = nn.MSELoss() if task == "regression" else nn.BCEWithLogitsLoss()
    # Optional early stopping: monitor validation loss, keep the best weights, stop after
    # `patience` epochs without improvement. Used to train a strong backbone to its best
    # without overfitting (the add-on demonstration); off by default so the cached backbones
    # are unchanged.
    use_es = bool(getattr(config, "early_stop", False)) and val_indices is not None and len(val_indices) > 0
    if use_es:
        val_loader = DataLoader([graphs[int(i)] for i in val_indices], batch_size=config.batch_size, shuffle=False)
        best_loss, best_state, bad = float("inf"), None, 0
    for _ in range(config.epochs):
        model.train()
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            out, _h = model(batch)
            loss = loss_fn(out, batch.y.float())
            loss.backward()
            optimizer.step()
        if use_es:
            model.eval()
            tot, n = 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device)
                    out, _h = model(batch)
                    bs = int(batch.y.size(0))
                    tot += float(loss_fn(out, batch.y.float())) * bs
                    n += bs
            vloss = tot / max(n, 1)
            if vloss < best_loss - 1e-5:
                best_loss, bad = vloss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= config.patience:
                    break
    if use_es and best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def _predict(model, graphs, indices, config: GnnConfig, task: str) -> np.ndarray:
    device = next(model.parameters()).device
    loader = DataLoader([graphs[int(i)] for i in indices], batch_size=config.batch_size, shuffle=False)
    model.eval()
    preds = []
    for batch in loader:
        batch = batch.to(device)
        out, _h = model(batch)
        if task == "classification":
            out = torch.sigmoid(out)
        preds.append(out.detach().cpu().numpy())
    return np.concatenate(preds).astype(np.float32)


@torch.no_grad()
def _embed(model, graphs, indices, config: GnnConfig) -> np.ndarray:
    device = next(model.parameters()).device
    loader = DataLoader([graphs[int(i)] for i in indices], batch_size=config.batch_size, shuffle=False)
    model.eval()
    embs = []
    for batch in loader:
        batch = batch.to(device)
        _out, h = model(batch)
        embs.append(h.detach().cpu().numpy())
    return np.concatenate(embs).astype(np.float32)


def prepare_gnn_cache(config: GnnConfig) -> Path:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    split_df = load_split(config.dataset, config.seed)
    labels = load_labels(config.dataset, split_df)
    metric = metric_for(config.dataset)
    task = task_from_metric(metric)
    graphs = [_mol_to_graph(s, y) for s, y in zip(split_df["drug"], labels)]

    fit_splits = ("train", "valid") if config.fit_on == "trainval" else ("train",)
    train_idx = np.flatnonzero(np.isin(split_df["split"].to_numpy(), fit_splits))
    oof_pred = np.full(labels.shape[0], np.nan, dtype=np.float32)
    oof_splits = _oof_splits(config, split_df, labels, train_idx, task)
    # Wall-clock of the full GNN pipeline (OOF folds + final fit/infer). This is the
    # one-time backbone cost shared by every readout/fusion built on this cache, so
    # the per-method fit_seconds stay attributable (GRiC's efficiency claim is about
    # the readout, not avoiding GNN training).
    t_train = time.perf_counter()
    for fold_train_pos, fold_holdout_pos in oof_splits:
        model = _fit_model(graphs, train_idx[fold_train_pos], config, task)
        oof_pred[train_idx[fold_holdout_pos]] = _predict(model, graphs, train_idx[fold_holdout_pos], config, task)

    final_model = _fit_model(graphs, train_idx, config, task)
    pred = _predict(final_model, graphs, np.arange(len(graphs)), config, task)
    embeddings = _embed(final_model, graphs, np.arange(len(graphs)), config)
    train_seconds = float(time.perf_counter() - t_train)

    out_dir = GNN_CACHE_ROOT / config.cache_version
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{config.dataset}_seed{config.seed:03d}.npz"
    tmp = out_path.with_suffix(".npz.tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            h=embeddings.astype(np.float32), pred=pred.astype(np.float32),
            oof_pred=oof_pred.astype(np.float32), y=labels.astype(np.float32),
            split=np.asarray(split_df["split"].astype(str), dtype=str),
            source=np.asarray(split_df["source"].astype(str), dtype=str),
            source_row_id=split_df["source_row_id"].to_numpy(dtype=np.int64),
            drug=np.asarray(split_df["drug"].astype(str), dtype=str),
            dataset=np.asarray([config.dataset], dtype=str),
            seed=np.asarray([config.seed], dtype=np.int64),
            metric=np.asarray([metric], dtype=str), task=np.asarray([task], dtype=str),
            architecture=np.asarray([config.architecture.lower()], dtype=str),
            train_seconds=np.asarray([train_seconds], dtype=np.float64),
            fit_on=np.asarray([config.fit_on], dtype=str),
        )
    tmp.replace(out_path)
    return out_path


def _oof_splits(config: GnnConfig, split_df, labels, train_idx, task):
    if config.oof_fold_mode == "scaffold":
        from rdkit.Chem.Scaffolds import MurckoScaffold

        def _scaf(smi: str) -> str:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return smi
            sc = MurckoScaffold.GetScaffoldForMol(mol)
            return Chem.MolToSmiles(sc) if sc is not None else smi

        scafs = [_scaf(s) for s in np.asarray(split_df["drug"])[train_idx]]
        uniq = {s: i for i, s in enumerate(dict.fromkeys(scafs))}
        groups = np.array([uniq[s] for s in scafs])
        ns = min(config.oof_folds, len(uniq))
        if ns >= 2:
            return list(GroupKFold(n_splits=ns).split(np.zeros(len(train_idx)), labels[train_idx], groups))
    return list(_splitter(labels[train_idx], task, config.seed, config.oof_folds).split(
        np.zeros(len(train_idx)), labels[train_idx]))
