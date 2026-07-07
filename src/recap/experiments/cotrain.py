"""End-to-end (co-trained) GNN+manual fusion reconstruction baselines.

Unlike GRiC (fixed GNN + leakage-controlled residual correction), here the GNN is trained
jointly with the fusion head, so gradients flow into the GNN. This tests whether co-training
overtakes GRiC, in particular on the small-data regime the method targets.

The backbone is selectable: architecture="gcn" co-trains a 2-layer GCN (a same-backbone
contrast that isolates co-train vs fixed), while passing a method-family encoder
(FH-GNN: dmpnn-style, MLFGNN: gat branch, Add-GNN reconstruction: gin-family) gives the
paper-level reconstruction setting. Same manual block, splits/seeds, and train+valid protocol
(select the epoch on validation, refit on train+valid, score the test once).

heads: concat (MLP-concat), fh, add, mlf (the fusion heads from fusion.py).
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool

from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.encoders.gnn import _mol_to_graph
from recap.eval.metrics import aligned, score_all, score_metric
from recap.experiments.fusion import AddGnnHead, FHGnnHead, MlfgnnHead
from recap.preprocess.manual import preprocess_manual

CLIP = 1e-6
HEADS = ("concat", "fh", "add", "mlf")
TIER = {f"cotrain_{k}": "main" for k in HEADS}
ATOM_DIM = 8


class CoTrainGNN(nn.Module):
    """GNN encoder co-trained with a fusion head over (graph emb, manual).

    architecture="gcn" uses an inline 2-layer GCN (the controlled same-backbone co-train);
    any other architecture reuses MolecularGraphEncoder for the paper-level reconstruction
    baselines (FH-GNN/D-MPNN-style, MLFGNN/GAT branch, ...). The encoder's own prediction head
    is ignored; we take its embedding h."""

    def __init__(self, man_dim, head_kind, architecture="gcn", hidden=128, n_layers=2, n_timesteps=2):
        super().__init__()
        self.arch = architecture
        if architecture == "gcn":
            self.conv1 = GCNConv(ATOM_DIM, hidden)
            self.conv2 = GCNConv(hidden, hidden)
        else:
            from recap.encoders.gnn import MolecularGraphEncoder
            self.encoder = MolecularGraphEncoder(ATOM_DIM, hidden, "regression", architecture, n_layers, n_timesteps)
        self.kind = head_kind
        if head_kind == "concat":
            self.head = nn.Sequential(nn.Linear(hidden + man_dim, 128), nn.ReLU(), nn.Linear(128, 1))
        else:
            self.head = {"fh": FHGnnHead, "add": AddGnnHead, "mlf": MlfgnnHead}[head_kind](hidden, man_dim)

    def forward(self, batch):
        if self.arch == "gcn":
            x = torch.relu(self.conv1(batch.x, batch.edge_index))
            x = torch.relu(self.conv2(x, batch.edge_index))
            h = global_mean_pool(x, batch.batch)
        else:
            _out, h = self.encoder(batch)
        if self.kind == "concat":
            return self.head(torch.cat([h, batch.manual], dim=1)).squeeze(-1)
        return self.head(h, batch.manual).squeeze(-1)


def _build_graphs(split, y_target, manual):
    graphs = []
    for smi, yt, m in zip(split["drug"], y_target, manual):
        g = _mol_to_graph(smi, float(yt))
        g.manual = torch.tensor(m, dtype=torch.float32).unsqueeze(0)
        graphs.append(g)
    return graphs


def _loader(graphs, idx, bs, shuffle):
    return DataLoader([graphs[int(i)] for i in idx], batch_size=bs, shuffle=shuffle)


@torch.no_grad()
def _predict(model, graphs, idx, dev, task):
    model.eval()
    out = []
    for batch in _loader(graphs, idx, 256, False):
        batch = batch.to(dev)
        o = model(batch)
        out.append((torch.sigmoid(o) if task == "classification" else o).cpu().numpy())
    return np.concatenate(out)


def _train(graphs, fit_idx, man_dim, head_kind, task, dev, seed, n_epochs, lr=1e-3, wd=1e-4,
           val_idx=None, val_y=None, metric=None, architecture="gcn", n_layers=2):
    """Train a co-trained model. If val_idx given, return (model_state_at_best, best_epoch);
    else train for n_epochs and return the model."""
    torch.manual_seed(seed)
    model = CoTrainGNN(man_dim, head_kind, architecture=architecture, n_layers=n_layers).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss() if task == "classification" else nn.MSELoss()
    loader = _loader(graphs, fit_idx, 128, True)
    best_state, best_obj, best_epoch = None, -np.inf, n_epochs
    for e in range(n_epochs):
        model.train()
        for batch in loader:
            batch = batch.to(dev)
            opt.zero_grad(set_to_none=True)
            loss_fn(model(batch), batch.y.float().view(-1)).backward()
            opt.step()
        if val_idx is not None:
            obj = aligned(score_metric(val_y, _predict(model, graphs, val_idx, dev, task), metric), metric)
            if obj > best_obj:
                best_obj, best_epoch = obj, e + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if val_idx is not None:
        return best_state, best_epoch
    return model


def run_cotrain_one(dataset, seed, heads=HEADS, device="cuda:0", sel_epochs=100,
                    architecture="gcn", n_layers=2) -> list[dict]:
    metric, task = metric_and_task(dataset)
    split = load_split(dataset, seed)
    labels = load_labels(dataset, split)
    tr = split["split"].to_numpy() == "train"
    va = split["split"].to_numpy() == "valid"
    te = split["split"].to_numpy() == "test"
    trval = tr | va
    tr_idx, va_idx, trval_idx, all_idx = np.flatnonzero(tr), np.flatnonzero(va), np.flatnonzero(trval), np.arange(len(labels))
    raw = load_features("all", dataset, split)[0]
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    def y_target(fit_mask):
        if task == "classification":
            return labels.astype(np.float64), (0.0, 1.0)
        mu, sd = float(labels[fit_mask].mean()), float(labels[fit_mask].std() + 1e-8)
        return ((labels - mu) / sd), (mu, sd)

    rows: list[dict] = []
    for hk in heads:
        t = time.perf_counter()
        # selection: manual + y standardized on train; pick best epoch on valid.
        # Validation labels are put on the model's output scale (yt_sel is standardized
        # for regression) so the MAE-based epoch selection is scored consistently.
        yt_sel, _ = y_target(tr)
        g_sel = _build_graphs(split, yt_sel, preprocess_manual(raw, tr))
        state, ep = _train(g_sel, tr_idx, raw.shape[1], hk, task, dev, seed, sel_epochs,
                           val_idx=va_idx, val_y=yt_sel[va], metric=metric,
                           architecture=architecture, n_layers=n_layers)
        # refit: manual + y standardized on train+valid; train ep epochs; predict test
        yt_tv, (mu, sd) = y_target(trval)
        g_tv = _build_graphs(split, yt_tv, preprocess_manual(raw, trval))
        model = _train(g_tv, trval_idx, raw.shape[1], hk, task, dev, seed, ep,
                       architecture=architecture, n_layers=n_layers)
        pred = _predict(model, g_tv, all_idx, dev, task)
        if task != "classification":
            pred = pred * sd + mu
        else:
            pred = np.clip(pred, CLIP, 1 - CLIP)
        name = f"cotrain_{hk}"
        rows.append({
            "dataset": dataset, "seed": seed, "block": "all", "variant": name, "tier": TIER[name],
            "backbone": architecture, "protocol": "trainval", "split": "test", "metric": metric, "task": task,
            "value": float(score_metric(labels[te], pred[te], metric)),
            "fit_seconds": float(time.perf_counter() - t), **score_all(labels[te], pred[te], task),
        })
    return rows
