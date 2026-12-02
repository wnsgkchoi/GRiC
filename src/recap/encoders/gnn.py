"""GNN encoders and frozen-score caches.

By default one fit per (dataset, seed) supplies the embeddings and GNN scores.
Fold scores for the OOF control and stacking can be added to the same cache.

The primary backbone is a 2-layer GCN; the other architectures are used only for
the backbone-robustness analysis (RQ5).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from rdkit import Chem
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GCNConv, GINConv, SAGEConv, global_mean_pool
from torch_geometric.nn.models import AttentiveFP

from recap.data.datasets import metric_for
from recap.data.loaders import check_cache_rows, load_labels, load_split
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
    with_oof: bool = False  # additional fold GNNs for the OOF control or stacking
    archived_training_order: bool = False  # reproduce the historical fold-first RNG sequence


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
    """Build a final-model cache, optionally adding fold scores to the same frozen GNN."""
    if config.fit_on not in ("train", "trainval"):
        raise ValueError("fit_on must be 'train' or 'trainval'")
    out_dir = GNN_CACHE_ROOT / config.cache_version
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{config.dataset}_seed{config.seed:03d}.npz"
    with FileLock(str(path) + ".lock"):
        _prepare_locked(config, path)
    return path


def _prepare_locked(config: GnnConfig, path: Path):
    split_df = load_split(config.dataset, config.seed)
    settings = ("architecture", "hidden_dim", "epochs", "batch_size", "lr", "n_layers", "n_timesteps")
    with_oof = config.with_oof or config.archived_training_order
    payload = {}
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            check_cache_rows(cache, split_df, config.fit_on)
            for key in settings:
                if key in cache and cache[key].item() != getattr(config, key):
                    raise ValueError(f"Existing GNN cache differs in {key}; use a distinct --cache-version")
            if ("archived_training_order" in cache
                    and cache["archived_training_order"].item() != config.archived_training_order):
                raise ValueError("Existing GNN cache has a different training order; use a distinct --cache-version")
            if with_oof and "oof_pred" in cache:
                released_mode = "scaffold" if config.cache_version.endswith("_scaffold_oof") else "random"
                for key, released_value in (("oof_folds", 3), ("oof_fold_mode", released_mode)):
                    value = cache[key].item() if key in cache else released_value
                    if value != getattr(config, key):
                        raise ValueError(f"Existing GNN cache differs in {key}; use a distinct --cache-version")
            if not with_oof or "oof_pred" in cache:
                return
            payload = {key: cache[key] for key in cache.files}

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    labels = load_labels(config.dataset, split_df)
    metric = metric_for(config.dataset)
    task = task_from_metric(metric)
    graphs = [_mol_to_graph(s, y) for s, y in zip(split_df["drug"], labels)]
    fit_splits = ("train", "valid") if config.fit_on == "trainval" else ("train",)
    train_idx = np.flatnonzero(split_df["split"].isin(fit_splits))
    start = time.perf_counter()
    if config.archived_training_order:
        oof = _fold_scores(config, split_df, graphs, labels, train_idx, task)
    if not payload:
        final_model = _fit_model(graphs, train_idx, config, task)
        indices = np.arange(len(graphs))
        payload = {
            "pred": _predict(final_model, graphs, indices, config, task),
            "h": _embed(final_model, graphs, indices, config),
            "y": labels.astype(np.float32),
            "split": split_df["split"].to_numpy(dtype=str),
            "source": split_df["source"].to_numpy(dtype=str),
            "source_row_id": split_df["source_row_id"].to_numpy(dtype=np.int64),
            "drug": split_df["drug"].to_numpy(dtype=str),
            "dataset": [config.dataset], "seed": [config.seed], "fit_on": [config.fit_on],
            "metric": [metric], "task": [task], "train_seconds": [0.0],
            "archived_training_order": [config.archived_training_order],
            **{key: [getattr(config, key)] for key in settings},
        }
    if with_oof:
        if not config.archived_training_order:
            # Fold scores are identical whether requested now or added on a later run.
            torch.manual_seed(config.seed)
            np.random.seed(config.seed)
            oof = _fold_scores(config, split_df, graphs, labels, train_idx, task)
        payload.update(oof_pred=oof, oof_folds=[config.oof_folds], oof_fold_mode=[config.oof_fold_mode])
    payload["train_seconds"] = np.asarray(payload["train_seconds"]) + (time.perf_counter() - start)
    tmp_path = path.with_suffix(".npz.tmp")
    try:
        with tmp_path.open("wb") as out:
            np.savez_compressed(out, **payload)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _fold_scores(config, split_df, graphs, labels, train_idx, task):
    oof = np.full(len(labels), np.nan, dtype=np.float32)
    for train_pos, hold_pos in _oof_splits(config, split_df, labels, train_idx, task):
        fold_model = _fit_model(graphs, train_idx[train_pos], config, task)
        oof[train_idx[hold_pos]] = _predict(fold_model, graphs, train_idx[hold_pos], config, task)
    return oof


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
