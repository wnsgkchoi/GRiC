#!/usr/bin/env python3
"""Reproduce Canonical GCN training, 22-endpoint evaluation, and Small-Clf-8 sensitivity checks.

Manuscript coverage:
    - Main Tables 2, 4, 6, 7 & Supplementary Tables S27, S28: 77-d Canonical GCN
      (DGL-LifeSci-style atom features, 3-layer residual GCN + BatchNorm +
      mean+max pooling, internal 90/10 early stopping and 70% val-ES, train-only
      target scaling) across all 22 TDC ADMET endpoints x 5 seeds.
    - Supplementary Table S30: Exploratory Small-Clf-8 score-compression and
      regularization sensitivity audit (probabilistically regularized Canonical GCN,
      small-capacity regularized variant, 3-fold OOF residual target, logit residual,
      penalized BCE LogitOffset, and score-divider sweeps T in {2, 4, 8}).

Subcommands:
    train              Train and cache 77-d Canonical GCN (val_es, clean_es, and epoch
                       snapshots {20, 40, 60, 80, 100}) across TDC endpoints and seeds.
    analyze            Evaluate 22-endpoint Canonical GCN + linear combiners and
                       validation-size sensitivity across cached checkpoints.
    alpha-sensitivity  Run Small-Clf-8 score-compression and regularization sensitivity
                       controls (Supplementary Table S30).

Example:
    python scripts/reproduce_canonical_gcn.py train --datasets all --device cuda:0
    python scripts/reproduce_canonical_gcn.py analyze
    python scripts/reproduce_canonical_gcn.py alpha-sensitivity --datasets all --device cuda:0
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import rankdata
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import KFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gric import PROBABILITY_CLIP_EPS
from recap.data.datasets import parse_datasets
from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task
from recap.eval.metrics import score_metric
from recap.paths import CACHE_ROOT, RESULTS_ROOT
from recap.preprocess.manual import preprocess_encoder

if TYPE_CHECKING:
    import torch
    from torch import nn

ATOM_TYPES = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca", "Fe",
    "As", "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag", "Pd", "Co",
    "Se", "Ti", "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn",
    "Zr", "Cr", "Pt", "Hg", "Pb",
]
HYB_TYPES = [
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
    Chem.HybridizationType.SP3D,
    Chem.HybridizationType.SP3D2,
]
ATOM_DIM = 77
SNAPSHOT_EPOCHS = (20, 40, 60, 80, 100)

TDC_OFFICIAL_GCN: dict[str, tuple[float, float]] = {
    "caco2_wang": (0.599, 0.104),
    "hia_hou": (0.936, 0.024),
    "pgp_broccatelli": (0.895, 0.021),
    "bioavailability_ma": (0.566, 0.115),
    "lipophilicity_astrazeneca": (0.541, 0.011),
    "solubility_aqsoldb": (0.907, 0.020),
    "bbb_martins": (0.842, 0.016),
    "ppbr_az": (10.194, 0.373),
    "vdss_lombardo": (0.457, 0.050),
    "cyp2c9_veith": (0.735, 0.004),
    "cyp2d6_veith": (0.616, 0.020),
    "cyp3a4_veith": (0.840, 0.010),
    "cyp2c9_substrate_carbonmangels": (0.344, 0.051),
    "cyp2d6_substrate_carbonmangels": (0.617, 0.039),
    "cyp3a4_substrate_carbonmangels": (0.590, 0.023),
    "half_life_obach": (0.239, 0.100),
    "clearance_hepatocyte_az": (0.366, 0.063),
    "clearance_microsome_az": (0.532, 0.033),
    "ld50_zhu": (0.649, 0.026),
    "herg": (0.738, 0.038),
    "ames": (0.818, 0.010),
    "dili": (0.859, 0.033),
}

SMALL_CLF_8 = [
    "dili",
    "hia_hou",
    "bioavailability_ma",
    "herg",
    "cyp2d6_substrate_carbonmangels",
    "cyp2c9_substrate_carbonmangels",
    "cyp3a4_substrate_carbonmangels",
    "pgp_broccatelli",
]

ALPHAS = np.logspace(2.0, 5.5, 15)
ALPHA_FIXED = 3000.0
GAMMA_GRID = np.linspace(0.0, 1.0, 21)
EPOCH_GRID = (20, 40, 60, 80, 100)
N_VAL_SIZES = (16, 32, 64, 128, 999999)
M_DRAWS = 50


def _one_hot(val: object, choices: list[object]) -> list[float]:
    vec = [0.0] * (len(choices) + 1)
    try:
        idx = choices.index(val)
    except ValueError:
        idx = len(choices)
    vec[idx] = 1.0
    return vec


def canonical_atom_features(atom: Chem.Atom) -> list[float]:
    """77-dim Canonical Atom Featurizer (DGL-LifeSci CanonicalAtomFeaturizer + chirality/ring)."""
    feats: list[float] = []
    feats.extend(_one_hot(atom.GetSymbol(), ATOM_TYPES))
    feats.extend(_one_hot(min(atom.GetTotalDegree(), 6), [0, 1, 2, 3, 4, 5]))
    feats.extend(_one_hot(min(atom.GetImplicitValence(), 6), [0, 1, 2, 3, 4, 5]))
    feats.append(float(atom.GetFormalCharge()) / 3.0)
    feats.append(float(atom.GetNumRadicalElectrons()))
    feats.extend(_one_hot(atom.GetHybridization(), HYB_TYPES))
    feats.append(float(atom.GetIsAromatic()))
    feats.extend(_one_hot(min(atom.GetTotalNumHs(), 4), [0, 1, 2, 3]))
    feats.append(float(atom.IsInRing()))
    cip = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else ""
    feats.extend([float(cip == "R"), float(cip == "S"), float(atom.HasProp("_ChiralityPossible"))])
    feats.append(atom.GetMass() * 0.01)
    return feats


@dataclass
class RawMolGraph:
    """CPU molecular graph arrays with precomputed Kipf-Welling normalized edge weights."""

    x: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    ew: np.ndarray


def smiles_to_raw_graph(smiles: str) -> RawMolGraph:
    """Convert SMILES string to a Kipf-Welling normalized 77-d molecular graph."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        return RawMolGraph(
            x=np.zeros((1, ATOM_DIM), dtype=np.float32),
            src=np.array([0], dtype=np.int64),
            dst=np.array([0], dtype=np.int64),
            ew=np.array([1.0], dtype=np.float32),
        )
    Chem.AssignStereochemistry(mol, cleanIt=True, force=False)
    n = mol.GetNumAtoms()
    x = np.asarray([canonical_atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    src_l = list(range(n))
    dst_l = list(range(n))
    deg = np.ones(n, dtype=np.float32)
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        src_l.extend((u, v))
        dst_l.extend((v, u))
        deg[u] += 1.0
        deg[v] += 1.0
    src = np.asarray(src_l, dtype=np.int64)
    dst = np.asarray(dst_l, dtype=np.int64)
    inv_sqrt_deg = 1.0 / np.sqrt(deg)
    ew = (inv_sqrt_deg[src] * inv_sqrt_deg[dst]).astype(np.float32)
    return RawMolGraph(x=x, src=src, dst=dst, ew=ew)


@dataclass
class PackedGraphSet:
    """Device-resident contiguous batch of packed molecular graphs."""

    num_mols: int
    x: torch.Tensor
    src: torch.Tensor
    dst: torch.Tensor
    ew: torch.Tensor
    node_mol: torch.Tensor
    edge_mol: torch.Tensor
    mol_n_nodes: torch.Tensor
    mol_n_nodes_cpu: np.ndarray
    mol_n_edges_cpu: np.ndarray


def pack_graphs_to_gpu(graphs: list[RawMolGraph], indices: np.ndarray, device: torch.device) -> PackedGraphSet:
    """Pack selected molecular graphs onto ``device``."""
    import torch

    sub = [graphs[int(i)] for i in indices]
    m = len(sub)
    n_counts = np.array([g.x.shape[0] for g in sub], dtype=np.int64)
    e_counts = np.array([g.src.shape[0] for g in sub], dtype=np.int64)
    n_offsets = np.zeros(m, dtype=np.int64)
    if m > 1:
        np.cumsum(n_counts[:-1], out=n_offsets[1:])

    x_cat = np.concatenate([g.x for g in sub], axis=0)
    src_cat = np.concatenate([g.src + off for g, off in zip(sub, n_offsets)], axis=0)
    dst_cat = np.concatenate([g.dst + off for g, off in zip(sub, n_offsets)], axis=0)
    ew_cat = np.concatenate([g.ew for g in sub], axis=0)
    node_mol = np.repeat(np.arange(m, dtype=np.int64), n_counts)
    edge_mol = np.repeat(np.arange(m, dtype=np.int64), e_counts)

    return PackedGraphSet(
        num_mols=m,
        x=torch.from_numpy(x_cat).to(device),
        src=torch.from_numpy(src_cat).to(device),
        dst=torch.from_numpy(dst_cat).to(device),
        ew=torch.from_numpy(ew_cat).to(device),
        node_mol=torch.from_numpy(node_mol).to(device),
        edge_mol=torch.from_numpy(edge_mol).to(device),
        mol_n_nodes=torch.from_numpy(n_counts.astype(np.float32)).to(device),
        mol_n_nodes_cpu=n_counts,
        mol_n_edges_cpu=e_counts,
    )


def _build_canonical_models():
    import torch
    from torch import nn

    class FastGCNLayer(nn.Module):
        """Sparse normalized-adjacency GCN propagation layer."""

        def __init__(self, hidden_dim: int):
            super().__init__()
            self.lin = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.bias = nn.Parameter(torch.zeros(hidden_dim))
            nn.init.xavier_uniform_(self.lin.weight)

        def forward(self, x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, ew: torch.Tensor) -> torch.Tensor:
            h = self.lin(x)
            out = torch.zeros_like(h)
            out.index_add_(0, dst, h[src] * ew.unsqueeze(-1))
            return out + self.bias

    class CanonicalGCN(nn.Module):
        """Three-layer residual 77-d Canonical GCN with mean+max readout pooling."""

        def __init__(
            self,
            in_dim: int = ATOM_DIM,
            hidden_dim: int = 256,
            emb_dim: int = 128,
            n_layers: int = 3,
            dropout: float = 0.15,
        ):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.input_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
            )
            self.convs = nn.ModuleList([FastGCNLayer(hidden_dim) for _ in range(n_layers)])
            self.bns = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(n_layers)])
            self.drop = nn.Dropout(dropout)
            self.readout_mlp = nn.Sequential(
                nn.Linear(hidden_dim * 2, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.head = nn.Linear(emb_dim, 1)

        def forward(
            self,
            x: torch.Tensor,
            src: torch.Tensor,
            dst: torch.Tensor,
            ew: torch.Tensor,
            local_mol: torch.Tensor,
            mol_deg: torch.Tensor,
            num_mols: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = self.input_proj(x)
            for conv, bn in zip(self.convs, self.bns):
                h_res = x
                x = conv(x, src, dst, ew)
                x = bn(x)
                x = torch.relu(x)
                x = self.drop(x)
                x = x + h_res

            g_sum = torch.zeros((num_mols, self.hidden_dim), device=x.device, dtype=x.dtype)
            g_sum.index_add_(0, local_mol, x)
            g_mean = g_sum / mol_deg.unsqueeze(-1)

            g_max = torch.full((num_mols, self.hidden_dim), -1e9, device=x.device, dtype=x.dtype)
            g_max.scatter_reduce_(0, local_mol.unsqueeze(-1).expand_as(x), x, reduce="amax", include_self=True)

            h = self.readout_mlp(torch.cat([g_mean, g_max], dim=-1))
            out = self.head(h).squeeze(-1)
            return out, h

    class SmallCapMeanGCN(nn.Module):
        """Low-capacity MeanPool-only 77-d GCN sensitivity architecture."""

        def __init__(
            self,
            in_dim: int = ATOM_DIM,
            hidden_dim: int = 64,
            emb_dim: int = 64,
            n_layers: int = 2,
            dropout: float = 0.50,
        ):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.input_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
            )
            self.convs = nn.ModuleList([FastGCNLayer(hidden_dim) for _ in range(n_layers)])
            self.bns = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(n_layers)])
            self.drop = nn.Dropout(dropout)
            self.readout_mlp = nn.Sequential(
                nn.Linear(hidden_dim, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.head = nn.Linear(emb_dim, 1)

        def forward(
            self,
            x: torch.Tensor,
            src: torch.Tensor,
            dst: torch.Tensor,
            ew: torch.Tensor,
            local_mol: torch.Tensor,
            mol_deg: torch.Tensor,
            num_mols: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = self.input_proj(x)
            for conv, bn in zip(self.convs, self.bns):
                h_res = x
                x = self.drop(torch.relu(bn(conv(x, src, dst, ew))))
                x = x + h_res
            g_sum = torch.zeros((num_mols, self.hidden_dim), device=x.device, dtype=x.dtype)
            g_sum.index_add_(0, local_mol, x)
            g_mean = g_sum / mol_deg.unsqueeze(-1)
            h = self.readout_mlp(g_mean)
            return self.head(h).squeeze(-1), h

    return FastGCNLayer, CanonicalGCN, SmallCapMeanGCN


def _make_target_scaler(y_fit: np.ndarray, is_clf: bool) -> tuple[float, float]:
    if is_clf:
        return 0.0, 1.0
    mu = float(np.mean(y_fit))
    sd = float(np.std(y_fit))
    return mu, (sd if sd > 1e-8 else 1.0)


def predict_packed(
    model: nn.Module,
    packed: PackedGraphSet,
    is_clf: bool,
    mu_y: float,
    sd_y: float,
    want_emb: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run inference over a packed graph batch without gradient tracking."""
    import torch

    with torch.no_grad():
        model.eval()
        out, h = model(
            packed.x,
            packed.src,
            packed.dst,
            packed.ew,
            packed.node_mol,
            packed.mol_n_nodes,
            packed.num_mols,
        )
        p = torch.sigmoid(out) if is_clf else (out * sd_y + mu_y)
        p_arr = p.cpu().numpy().astype(np.float32)
        h_arr = h.cpu().numpy().astype(np.float32) if want_emb else None
        return p_arr, h_arr


def _prepare_epoch_batches_nosync(packed: PackedGraphSet, perm_cpu: np.ndarray, bs: int, drop_last: bool):
    import torch

    device = packed.x.device
    m_total = packed.num_mols
    if drop_last and m_total > bs and (m_total % bs == 1):
        m_used = m_total - 1
        perm_used_cpu = perm_cpu[:m_used]
    else:
        m_used = m_total
        perm_used_cpu = perm_cpu

    perm_used_gpu = torch.from_numpy(perm_used_cpu).to(device)
    n_batches = (m_used + bs - 1) // bs

    rank_cpu = np.full(m_total, m_total + bs, dtype=np.int64)
    rank_cpu[perm_used_cpu] = np.arange(m_used, dtype=np.int64)
    rank_gpu = torch.from_numpy(rank_cpu).to(device)

    mol_batch = torch.div(rank_gpu, bs, rounding_mode="floor")
    mol_local = rank_gpu - mol_batch * bs

    n_batch_id = mol_batch[packed.node_mol]
    node_order = torch.argsort(n_batch_id)
    inv_node = torch.empty_like(node_order)
    inv_node[node_order] = torch.arange(node_order.numel(), dtype=torch.long, device=device)

    e_batch_id = mol_batch[packed.edge_mol]
    edge_order = torch.argsort(e_batch_id)

    x_ep = packed.x[node_order]
    local_mol_ep = mol_local[packed.node_mol[node_order]]
    src_ep = inv_node[packed.src[edge_order]]
    dst_ep = inv_node[packed.dst[edge_order]]
    ew_ep = packed.ew[edge_order]

    mol_nodes_perm_cpu = packed.mol_n_nodes_cpu[perm_used_cpu]
    mol_edges_perm_cpu = packed.mol_n_edges_cpu[perm_used_cpu]
    mol_nodes_perm_gpu = packed.mol_n_nodes[perm_used_gpu]

    b_sizes = []
    b_n_counts = []
    b_e_counts = []
    b_mol_degs = []
    for b in range(n_batches):
        s0, s1 = b * bs, min((b + 1) * bs, m_used)
        b_sizes.append(s1 - s0)
        b_n_counts.append(int(mol_nodes_perm_cpu[s0:s1].sum()))
        b_e_counts.append(int(mol_edges_perm_cpu[s0:s1].sum()))
        b_mol_degs.append(mol_nodes_perm_gpu[s0:s1])

    return perm_used_gpu, x_ep, src_ep, dst_ep, ew_ep, local_mol_ep, b_sizes, b_n_counts, b_e_counts, b_mol_degs


def _choose_bs_and_lr(n_fit: int) -> tuple[int, float]:
    if n_fit < 600:
        return 48, 1e-3
    if n_fit < 1800:
        return 64, 1e-3
    if n_fit < 4500:
        return 160, 1.3e-3
    return 384, 1.6e-3


def train_gcn_with_es(
    all_packed: PackedGraphSet,
    raw_graphs: list[RawMolGraph],
    y_all: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray | None,
    is_clf: bool,
    metric: str,
    seed: int,
    device: torch.device,
    max_epochs: int = 100,
    min_epochs: int = 16,
    eval_every: int = 4,
    patience_checks: int = 6,
    snapshot_epochs: tuple[int, ...] = (),
) -> tuple[nn.Module, float, float, dict[int, np.ndarray]]:
    """Train CanonicalGCN with early stopping and optional intermediate snapshots."""
    import torch
    from torch import nn

    _, CanonicalGCN, _ = _build_canonical_models()
    torch.manual_seed(10_000 + seed)
    np.random.seed(10_000 + seed)

    mu_y, sd_y = _make_target_scaler(y_all[fit_idx], is_clf)
    y_scaled = (y_all - mu_y) / sd_y

    fit_packed = pack_graphs_to_gpu(raw_graphs, fit_idx, device)
    y_fit_gpu = torch.from_numpy(y_scaled[fit_idx].astype(np.float32)).to(device)

    val_packed = None
    y_val_raw = None
    if val_idx is not None and len(val_idx) > 0:
        val_packed = pack_graphs_to_gpu(raw_graphs, val_idx, device)
        y_val_raw = y_all[val_idx].astype(np.float64)

    bs, lr = _choose_bs_and_lr(len(fit_idx))
    drop_last = (len(fit_idx) % bs == 1) and len(fit_idx) > bs
    higher_better = metric in ("roc-auc", "pr-auc", "spearman")

    model = CanonicalGCN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max" if higher_better else "min", factor=0.5, patience=2, min_lr=5e-5
    )

    if is_clf:
        loss_fn = nn.BCEWithLogitsLoss()
    elif metric == "mae":
        loss_fn = nn.SmoothL1Loss(beta=0.25)
    else:
        loss_fn = nn.MSELoss()

    best_vscore = -float("inf") if higher_better else float("inf")
    best_state = None
    bad_checks = 0
    es_stopped = False
    snapshots: dict[int, np.ndarray] = {}
    rng = np.random.default_rng(20_000 + seed)
    max_snap = max(snapshot_epochs) if snapshot_epochs else 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm_cpu = rng.permutation(fit_packed.num_mols)
        (
            perm_used_gpu,
            x_ep,
            src_ep,
            dst_ep,
            ew_ep,
            local_mol_ep,
            b_sizes,
            b_n_counts,
            b_e_counts,
            b_mol_degs,
        ) = _prepare_epoch_batches_nosync(fit_packed, perm_cpu, bs, drop_last)

        n_off = 0
        e_off = 0
        m_off = 0
        for b_sz, n_cnt, e_cnt, m_deg in zip(b_sizes, b_n_counts, b_e_counts, b_mol_degs):
            xb = x_ep[n_off : n_off + n_cnt]
            lm = local_mol_ep[n_off : n_off + n_cnt]
            sb = src_ep[e_off : e_off + e_cnt] - n_off
            db = dst_ep[e_off : e_off + e_cnt] - n_off
            ewb = ew_ep[e_off : e_off + e_cnt]
            yb = y_fit_gpu[perm_used_gpu[m_off : m_off + b_sz]]

            optimizer.zero_grad(set_to_none=True)
            out, _ = model(xb, sb, db, ewb, lm, m_deg, b_sz)
            loss = loss_fn(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            n_off += n_cnt
            e_off += e_cnt
            m_off += b_sz

        if ep in snapshot_epochs:
            p_snap, _ = predict_packed(model, all_packed, is_clf, mu_y, sd_y, want_emb=False)
            snapshots[ep] = p_snap

        if (
            (not es_stopped)
            and val_packed is not None
            and y_val_raw is not None
            and ep >= min_epochs
            and (ep % eval_every == 0 or ep == max_epochs)
        ):
            p_val, _ = predict_packed(model, val_packed, is_clf, mu_y, sd_y, want_emb=False)
            pv = np.clip(p_val, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if is_clf else p_val
            try:
                vscore = float(score_metric(y_val_raw, pv.astype(np.float64), metric))
            except Exception:
                vscore = -1e9 if higher_better else 1e9
            if not np.isfinite(vscore):
                vscore = -1e9 if higher_better else 1e9

            scheduler.step(vscore)
            improved = (vscore > best_vscore + 1e-5) if higher_better else (vscore < best_vscore - 1e-5)
            if improved or best_state is None:
                best_vscore = vscore
                bad_checks = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad_checks += 1
                if bad_checks >= patience_checks:
                    es_stopped = True
                    if ep >= max_snap:
                        break

    if best_state is not None:
        model.load_state_dict(best_state)
    del fit_packed, val_packed, y_fit_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model, mu_y, sd_y, snapshots


def train_one_dataset(
    ds: str,
    seeds: tuple[int, ...],
    cache_dir: Path,
    device_str: str,
) -> dict[str, object]:
    """Train and cache val_es and clean_es Canonical GCN checkpoints for one dataset."""
    import torch

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str)
    metric, task = metric_and_task(ds)
    is_clf = task == "classification"

    sp0 = load_split(ds, seeds[0])
    all_cached = all((cache_dir / f"{ds}_seed{s:03d}.npz").exists() for s in seeds)
    graphs0 = [] if all_cached else [smiles_to_raw_graph(s) for s in sp0["drug"]]
    all_idx0 = np.arange(len(graphs0), dtype=np.int64)
    all_packed0 = None if all_cached else pack_graphs_to_gpu(graphs0, all_idx0, device)
    y0 = load_labels(ds, sp0).astype(np.float64)

    ves_scores = []
    ces_scores = []
    for seed in seeds:
        npz_path = cache_dir / f"{ds}_seed{seed:03d}.npz"
        sp = load_split(ds, seed)
        same_order = (
            np.array_equal(sp["source"].to_numpy(), sp0["source"].to_numpy())
            and np.array_equal(sp["source_row_id"].to_numpy(), sp0["source_row_id"].to_numpy())
        )
        if same_order and all_packed0 is not None:
            graphs = graphs0
            all_packed = all_packed0
            y_all = y0
        elif not npz_path.exists():
            graphs = [smiles_to_raw_graph(s) for s in sp["drug"]]
            all_packed = pack_graphs_to_gpu(graphs, np.arange(len(graphs), dtype=np.int64), device)
            y_all = load_labels(ds, sp).astype(np.float64)
        else:
            graphs = []
            all_packed = None
            y_all = load_labels(ds, sp).astype(np.float64)

        tr_mask = (sp["split"] == "train").to_numpy()
        va_mask = (sp["split"] == "valid").to_numpy()
        te_mask = (sp["split"] == "test").to_numpy()
        tr_idx = np.flatnonzero(tr_mask)
        va_idx = np.flatnonzero(va_mask)

        need_run = True
        if npz_path.exists():
            try:
                with np.load(npz_path, allow_pickle=False) as z:
                    if (
                        all(f"pred_ep{ep}" in z for ep in SNAPSHOT_EPOCHS)
                        and "pred_val_es" in z
                        and "pred_clean_es" in z
                    ):
                        p_val_es = z["pred_val_es"].astype(np.float64)
                        p_clean_es = z["pred_clean_es"].astype(np.float64)
                        need_run = False
            except Exception:
                need_run = True

        if need_run:
            if all_packed is None:
                graphs = [smiles_to_raw_graph(s) for s in sp["drug"]]
                all_packed = pack_graphs_to_gpu(graphs, np.arange(len(graphs), dtype=np.int64), device)
            m_ves, mu_v, sd_v, _ = train_gcn_with_es(
                all_packed,
                graphs,
                y_all,
                tr_idx,
                va_idx,
                is_clf,
                metric,
                seed,
                device,
                max_epochs=100,
                min_epochs=16,
                eval_every=4,
                patience_checks=6,
                snapshot_epochs=(),
            )
            p_val_es_f, h_val_es_f = predict_packed(m_ves, all_packed, is_clf, mu_v, sd_v, want_emb=True)

            if is_clf:
                skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=2026 + seed)
                in_tr_rel, in_va_rel = next(skf.split(np.zeros(len(tr_idx)), y_all[tr_idx].astype(int)))
            else:
                kf = KFold(n_splits=10, shuffle=True, random_state=2026 + seed)
                in_tr_rel, in_va_rel = next(kf.split(np.zeros(len(tr_idx))))
            m_ces, mu_c, sd_c, snaps = train_gcn_with_es(
                all_packed,
                graphs,
                y_all,
                tr_idx[in_tr_rel],
                tr_idx[in_va_rel],
                is_clf,
                metric,
                100 + seed,
                device,
                max_epochs=100,
                min_epochs=16,
                eval_every=4,
                patience_checks=6,
                snapshot_epochs=SNAPSHOT_EPOCHS,
            )
            p_clean_es_f, h_clean_es_f = predict_packed(m_ces, all_packed, is_clf, mu_c, sd_c, want_emb=True)

            payload = {
                "pred_val_es": p_val_es_f,
                "h_val_es": h_val_es_f,
                "pred_clean_es": p_clean_es_f,
                "h_clean_es": h_clean_es_f,
                **{f"pred_ep{ep}": snaps[ep] for ep in SNAPSHOT_EPOCHS},
                "y": y_all.astype(np.float32),
                "split": sp["split"].to_numpy(dtype=str),
            }
            np.savez_compressed(npz_path, **payload)
            p_val_es = p_val_es_f.astype(np.float64)
            p_clean_es = p_clean_es_f.astype(np.float64)

        pv = np.clip(p_val_es[te_mask], PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if is_clf else p_val_es[te_mask]
        pc = np.clip(p_clean_es[te_mask], PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if is_clf else p_clean_es[te_mask]
        ves_scores.append(float(score_metric(y_all[te_mask], pv, metric)))
        ces_scores.append(float(score_metric(y_all[te_mask], pc, metric)))

    del all_packed0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    dt = time.time() - t0
    m_ves_sc = float(np.mean(ves_scores))
    m_ces_sc = float(np.mean(ces_scores))
    print(f"  [{device_str}] {ds:32s} ({metric:8s}) | val_es={m_ves_sc:.4f} | clean_es={m_ces_sc:.4f} | {dt:.1f}s", flush=True)
    return {"dataset": ds, "metric": metric, "val_es": m_ves_sc, "clean_es": m_ces_sc, "seconds": dt}


def _to_loss(score: float, metric: str) -> float:
    return float(score) if metric == "mae" else float(1.0 - score)


def _preprocess_manual_fast(rf_np: np.ndarray, tr_mask: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        x = torch.from_numpy(np.array(rf_np, dtype=np.float32, copy=True))
        xt = x[torch.from_numpy(np.array(tr_mask, copy=True))]
        med = torch.nanmedian(xt, dim=0).values
        med = torch.where(torch.isnan(med), torch.zeros_like(med), med)
        xt_imp = torch.where(torch.isnan(xt), med.unsqueeze(0), xt)
        lo = torch.quantile(xt_imp, 0.01, dim=0)
        hi = torch.quantile(xt_imp, 0.99, dim=0)
        xt_clip = torch.clamp(xt_imp, lo, hi)
        mu = xt_clip.mean(dim=0)
        sd = xt_clip.std(dim=0, unbiased=False)
        sd = torch.where(sd == 0, torch.ones_like(sd), sd)
        x_all = torch.where(torch.isnan(x), med.unsqueeze(0), x)
        x_all = (torch.clamp(x_all, lo, hi) - mu) / sd
        return x_all.numpy().astype(np.float64)


def _preprocess_encoder_fast(h_np: np.ndarray, tr_mask: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        x = torch.from_numpy(np.array(h_np, dtype=np.float32, copy=True))
        xt = x[torch.from_numpy(np.array(tr_mask, copy=True))]
        med = torch.nanmedian(xt, dim=0).values
        med = torch.where(torch.isnan(med), torch.zeros_like(med), med)
        xt_imp = torch.where(torch.isnan(xt), med.unsqueeze(0), xt)
        mu = xt_imp.mean(dim=0)
        sd = xt_imp.std(dim=0, unbiased=False)
        sd = torch.where(sd == 0, torch.ones_like(sd), sd)
        x_all = (torch.where(torch.isnan(x), med.unsqueeze(0), x) - mu) / sd
        return x_all.numpy().astype(np.float64)


def _solve_ridge_grid_cpu(
    x_tr_np: np.ndarray,
    x_va_np: np.ndarray,
    x_te_np: np.ndarray,
    targets: dict[str, np.ndarray],
    alphas_np: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    mu_x = x_tr_np.mean(axis=0, keepdims=True)
    xc = x_tr_np - mu_x
    xvc = x_va_np - mu_x
    xec = x_te_np - mu_x
    n, d = xc.shape

    t_names = list(targets.keys())
    t_means = [float(targets[k].mean()) for k in t_names]
    y_mat = np.column_stack([targets[k] - m for k, m in zip(t_names, t_means)]).astype(np.float64)

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if n <= d:
        k_mat = xc @ xc.T
        eigvals, u_mat = np.linalg.eigh(k_mat)
        eigvals = np.maximum(eigvals, 0.0)
        uty = u_mat.T @ y_mat
        kv_u = (xvc @ xc.T) @ u_mat
        ke_u = (xec @ xc.T) @ u_mat
        for ti, name in enumerate(t_names):
            coeff = uty[:, ti : ti + 1] / (eigvals[:, None] + alphas_np[None, :])
            out[name] = ((kv_u @ coeff).T + t_means[ti], (ke_u @ coeff).T + t_means[ti])
    else:
        c_mat = xc.T @ xc
        eigvals, v_mat = np.linalg.eigh(c_mat)
        eigvals = np.maximum(eigvals, 0.0)
        vtxy = v_mat.T @ (xc.T @ y_mat)
        xv_v = xvc @ v_mat
        xe_v = xec @ v_mat
        for ti, name in enumerate(t_names):
            coeff = vtxy[:, ti : ti + 1] / (eigvals[:, None] + alphas_np[None, :])
            out[name] = ((xv_v @ coeff).T + t_means[ti], (xe_v @ coeff).T + t_means[ti])
    return out


def _score_rows_vec(y_sub: np.ndarray, p_raw: np.ndarray, metric: str, is_clf: bool) -> np.ndarray:
    p_arr = np.clip(p_raw, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if is_clf else p_raw
    if metric == "mae":
        return np.mean(np.abs(p_arr - y_sub[None, :]), axis=1)
    if is_clf:
        pos_mask = y_sub > 0.5
        n_pos = int(pos_mask.sum())
        n_neg = len(y_sub) - n_pos
        if n_pos == 0 or n_neg == 0:
            q = np.clip(p_arr, 1e-6, 1.0 - 1e-6)
            return np.mean(y_sub[None, :] * np.log(q) + (1.0 - y_sub[None, :]) * np.log(1.0 - q), axis=1)
        if metric == "roc-auc":
            ranks = rankdata(p_arr, method="average", axis=1)
            return (ranks[:, pos_mask].sum(axis=1) - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)
        order = np.argsort(-p_arr, axis=1, kind="mergesort")
        y_ord = pos_mask[order].astype(np.float64)
        tp = np.cumsum(y_ord, axis=1)
        prec = tp / np.arange(1, len(y_sub) + 1, dtype=np.float64)[None, :]
        return (prec * y_ord).sum(axis=1) / n_pos
    ry = rankdata(y_sub, method="average")
    ry_c = ry - ry.mean()
    ry_n = float(np.sqrt(np.sum(ry_c**2)))
    if ry_n < 1e-12:
        return -np.mean((p_arr - y_sub[None, :]) ** 2, axis=1)
    rp = rankdata(p_arr, method="average", axis=1)
    rp_c = rp - rp.mean(axis=1, keepdims=True)
    rp_n = np.sqrt(np.sum(rp_c**2, axis=1))
    return np.where(rp_n > 1e-12, (rp_c @ ry_c) / (rp_n * ry_n), -1.0)


def _pick_best_candidate_vec(y_sub: np.ndarray, p_raw: np.ndarray, metric: str, is_clf: bool) -> int:
    scs = _score_rows_vec(y_sub, p_raw, metric, is_clf)
    return int(np.argmin(scs)) if metric == "mae" else int(np.argmax(scs))


def _sample_val_subsets(y_va: np.ndarray, is_clf: bool, n_sub: int, m_draws: int, base_seed: int) -> list[np.ndarray]:
    n_full = len(y_va)
    if n_sub >= n_full:
        return [np.arange(n_full, dtype=np.int64)]
    rng = np.random.default_rng(base_seed)
    pos = np.flatnonzero(y_va > 0.5)
    neg = np.flatnonzero(y_va <= 0.5)
    subsets = []
    for _ in range(m_draws):
        if is_clf and len(pos) >= 1 and len(neg) >= 1:
            p1 = int(rng.choice(pos))
            n1 = int(rng.choice(neg))
            rem = np.setdiff1d(np.arange(n_full), [p1, n1], assume_unique=True)
            extra = rng.choice(rem, size=n_sub - 2, replace=False)
            idx = np.concatenate([[p1, n1], extra])
        else:
            idx = rng.choice(n_full, size=n_sub, replace=False)
        subsets.append(idx.astype(np.int64))
    return subsets


def eval_one_dataset_cached(
    ds: str,
    cache_dir: Path,
    leg_score: float = float("nan"),
) -> tuple[list[dict], list[dict]]:
    """Evaluate cached Canonical GCN predictions and validation-selection sensitivity for one endpoint."""
    td0 = time.time()
    metric, task = metric_and_task(ds)
    is_clf = task == "classification"
    alphas_all = np.sort(np.unique(np.append(ALPHAS, ALPHA_FIXED)))
    idx_fixed = int(np.argmin(np.abs(alphas_all - ALPHA_FIXED)))

    sp0 = load_split(ds, 0)
    y0 = load_labels(ds, sp0).astype(np.float64)
    rf0 = load_features("all", ds, sp0)[0]
    key_to_idx0 = {
        (str(s_v), int(r_v)): i_v
        for i_v, (s_v, r_v) in enumerate(zip(sp0["source"].to_numpy(), sp0["source_row_id"].to_numpy()))
    }

    bench_rows = []
    sens_rows = []

    for seed in range(5):
        npz_path = cache_dir / f"{ds}_seed{seed:03d}.npz"
        sp = load_split(ds, seed)
        same_order = (
            np.array_equal(sp["source"].to_numpy(), sp0["source"].to_numpy())
            and np.array_equal(sp["source_row_id"].to_numpy(), sp0["source_row_id"].to_numpy())
        )
        if same_order:
            y_all = y0
            rf = rf0
        else:
            perm_idx = np.array(
                [key_to_idx0[(str(s_v), int(r_v))] for s_v, r_v in zip(sp["source"].to_numpy(), sp["source_row_id"].to_numpy())],
                dtype=np.int64,
            )
            y_all = y0[perm_idx]
            rf = rf0[perm_idx]

        tr_mask = (sp["split"] == "train").to_numpy()
        va_mask = (sp["split"] == "valid").to_numpy()
        te_mask = (sp["split"] == "test").to_numpy()
        y_tr, y_va, y_te = y_all[tr_mask], y_all[va_mask], y_all[te_mask]

        with np.load(npz_path, allow_pickle=False) as z:
            p_ves = z["pred_val_es"].astype(np.float64)
            p_ces = z["pred_clean_es"].astype(np.float64)
            h_ces = z["h_clean_es"].astype(np.float64)
            snaps = {ep: z[f"pred_ep{ep}"].astype(np.float64) for ep in EPOCH_GRID}

        if is_clf:
            p_ves = np.clip(p_ves, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            p_ces = np.clip(p_ces, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            snaps = {ep: np.clip(v, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) for ep, v in snaps.items()}

        m_std = _preprocess_manual_fast(rf, tr_mask)
        x_tr, x_va, x_te = m_std[tr_mask], m_std[va_mask], m_std[te_mask]

        targets = {
            "y": y_tr,
            "res_ves": y_tr - p_ves[tr_mask],
            "res_ces": y_tr - p_ces[tr_mask],
        }
        for ep in EPOCH_GRID:
            targets[f"res_ep{ep}"] = y_tr - snaps[ep][tr_mask]

        rg = _solve_ridge_grid_cpu(x_tr, x_va, x_te, targets, alphas_all)

        hc_std = _preprocess_encoder_fast(h_ces, tr_mask)
        cat_rg = _solve_ridge_grid_cpu(
            np.hstack([hc_std[tr_mask], x_tr]),
            np.hstack([hc_std[va_mask], x_va]),
            np.hstack([hc_std[te_mask], x_te]),
            {"cat": y_tr},
            alphas_all,
        )["cat"]

        p_mu = float(p_ces[tr_mask].mean())
        p_sd = float(p_ces[tr_mask].std())
        if p_sd < 1e-8:
            p_sd = 1.0
        stk_tr = np.column_stack([(p_ces[tr_mask] - p_mu) / p_sd, x_tr])
        stk_va = np.column_stack([(p_ces[va_mask] - p_mu) / p_sd, x_va])
        stk_te = np.column_stack([(p_ces[te_mask] - p_mu) / p_sd, x_te])
        stk_rg = _solve_ridge_grid_cpu(stk_tr, stk_va, stk_te, {"stk": y_tr}, alphas_all)["stk"]

        def _eval_te(vec: np.ndarray) -> float:
            v = np.clip(vec, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if is_clf else vec
            return float(score_metric(y_te, v, metric))

        feat_fix_te = rg["y"][1][idx_fixed]
        gric_ves_te = p_ves[te_mask] + rg["res_ves"][1][idx_fixed]
        gric_ces_te = p_ces[te_mask] + rg["res_ces"][1][idx_fixed]
        eq_ves_te = 0.5 * p_ves[te_mask] + 0.5 * feat_fix_te
        eq_ces_te = 0.5 * p_ces[te_mask] + 0.5 * feat_fix_te
        cat_ces_te = cat_rg[1][idx_fixed]
        stk_ces_te = stk_rg[1][idx_fixed]

        bench_rows.append(
            {
                "dataset": ds,
                "metric": metric,
                "seed": seed,
                "n_tr": int(tr_mask.sum()),
                "n_val": int(va_mask.sum()),
                "legacy_gcn20": leg_score,
                "tdc_official_gcn": TDC_OFFICIAL_GCN[ds][0],
                "tdc_official_gcn_sd": TDC_OFFICIAL_GCN[ds][1],
                "canonical_gcn_val_es": _eval_te(p_ves[te_mask]),
                "canonical_gcn_clean_es": _eval_te(p_ces[te_mask]),
                "feat_ridge_fixed": _eval_te(feat_fix_te),
                "gric_on_val_es": _eval_te(gric_ves_te),
                "gric_on_clean_es": _eval_te(gric_ces_te),
                "equal_avg_on_val_es": _eval_te(eq_ves_te),
                "equal_avg_on_clean_es": _eval_te(eq_ces_te),
                "concat_fixed_clean_es": _eval_te(cat_ces_te),
                "stacking_is_fixed_clean_es": _eval_te(stk_ces_te),
            }
        )

        fixed_scores = {
            "Upstream_CleanES_Fixed": _eval_te(p_ces[te_mask]),
            "Feat_Ridge_Fixed": _eval_te(feat_fix_te),
            "GRiC_Fixed": _eval_te(gric_ces_te),
            "Equal_Avg_Fixed": _eval_te(eq_ces_te),
            "Concat_Fixed": _eval_te(cat_ces_te),
            "Stacking_IS_Fixed": _eval_te(stk_ces_te),
        }

        gric_va_grid = p_ces[va_mask][None, :] + rg["res_ces"][0]
        gric_te_scores = _score_rows_vec(y_te, p_ces[te_mask][None, :] + rg["res_ces"][1], metric, is_clf)

        feat_va_grid = rg["y"][0]
        feat_te_scores = _score_rows_vec(y_te, rg["y"][1], metric, is_clf)

        cat_va_grid = cat_rg[0]
        cat_te_scores = _score_rows_vec(y_te, cat_rg[1], metric, is_clf)

        stk_va_grid = stk_rg[0]
        stk_te_scores = _score_rows_vec(y_te, stk_rg[1], metric, is_clf)

        ep_va_grid = np.vstack([snaps[ep][va_mask] for ep in EPOCH_GRID])
        ep_te_scores = _score_rows_vec(y_te, np.vstack([snaps[ep][te_mask] for ep in EPOCH_GRID]), metric, is_clf)

        gric2d_va_grid = np.vstack([snaps[ep][va_mask][None, :] + rg[f"res_ep{ep}"][0] for ep in EPOCH_GRID])
        gric2d_te_mat = np.vstack([snaps[ep][te_mask][None, :] + rg[f"res_ep{ep}"][1] for ep in EPOCH_GRID])
        gric2d_te_scores = _score_rows_vec(y_te, gric2d_te_mat, metric, is_clf)

        valw1_va_grid = GAMMA_GRID[:, None] * p_ces[va_mask][None, :] + (1.0 - GAMMA_GRID[:, None]) * rg["y"][0][idx_fixed][None, :]
        valw1_te_mat = GAMMA_GRID[:, None] * p_ces[te_mask][None, :] + (1.0 - GAMMA_GRID[:, None]) * feat_fix_te[None, :]
        valw1_te_scores = _score_rows_vec(y_te, valw1_te_mat, metric, is_clf)

        g_sub = GAMMA_GRID[::2]
        valw2_va_grid = np.vstack(
            [g_sub[:, None] * p_ces[va_mask][None, :] + (1.0 - g_sub[:, None]) * rg["y"][0][ai][None, :] for ai in range(len(alphas_all))]
        )
        valw2_te_mat = np.vstack(
            [g_sub[:, None] * p_ces[te_mask][None, :] + (1.0 - g_sub[:, None]) * rg["y"][1][ai][None, :] for ai in range(len(alphas_all))]
        )
        valw2_te_scores = _score_rows_vec(y_te, valw2_te_mat, metric, is_clf)

        tuned_families = {
            "Upstream_Epoch_Tuned": (ep_va_grid, ep_te_scores),
            "Feat_Ridge_Tuned": (feat_va_grid, feat_te_scores),
            "GRiC_Tuned": (gric_va_grid, gric_te_scores),
            "GRiC_Epoch_Lambda_Tuned": (gric2d_va_grid, gric2d_te_scores),
            "ValW_1D_Tuned": (valw1_va_grid, valw1_te_scores),
            "ValW_2D_Tuned": (valw2_va_grid, valw2_te_scores),
            "Concat_Tuned": (cat_va_grid, cat_te_scores),
            "Stacking_IS_Tuned": (stk_va_grid, stk_te_scores),
        }

        for nv in N_VAL_SIZES:
            b_label = "Full" if nv >= len(y_va) else str(nv)
            if nv > len(y_va) and nv != 999999:
                continue
            subs = _sample_val_subsets(y_va, is_clf, nv, M_DRAWS, 70_000 + seed * 97 + nv)

            for m_name, f_sc in fixed_scores.items():
                fl = _to_loss(f_sc, metric)
                sens_rows.append(
                    {
                        "dataset": ds,
                        "metric": metric,
                        "seed": seed,
                        "n_tr": int(tr_mask.sum()),
                        "n_val_budget": b_label,
                        "method": m_name,
                        "mean_score": f_sc,
                        "sd_draws": 0.0,
                        "mean_loss": fl,
                        "p90_loss": fl,
                    }
                )

            for m_name, (va_grid, te_arr) in tuned_families.items():
                draw_scores = []
                for sub in subs:
                    best_k = _pick_best_candidate_vec(y_va[sub], va_grid[:, sub], metric, is_clf)
                    draw_scores.append(float(te_arr[best_k]))
                d_arr = np.array(draw_scores, dtype=np.float64)
                l_arr = np.array([_to_loss(x, metric) for x in d_arr], dtype=np.float64)
                sens_rows.append(
                    {
                        "dataset": ds,
                        "metric": metric,
                        "seed": seed,
                        "n_tr": int(tr_mask.sum()),
                        "n_val_budget": b_label,
                        "method": m_name,
                        "mean_score": float(d_arr.mean()),
                        "sd_draws": float(d_arr.std()),
                        "mean_loss": float(l_arr.mean()),
                        "p90_loss": float(np.percentile(l_arr, 90)),
                    }
                )

    print(f"  [Analysis] {ds:32s} done in {time.time() - td0:.1f}s", flush=True)
    return bench_rows, sens_rows


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _fit_temperature_bce(logits_cal: np.ndarray, y_cal: np.ndarray) -> float:
    y = y_cal.astype(np.float64)
    z = logits_cal.astype(np.float64)

    def nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        p = np.clip(_sigmoid(z / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(np.log(0.25), np.log(10.0)), method="bounded")
    return float(np.exp(res.x))


def _train_bce_gcn(
    model: nn.Module,
    all_packed: PackedGraphSet,
    raw_graphs: list[RawMolGraph],
    y_all: np.ndarray,
    fit_idx: np.ndarray,
    cal_idx: np.ndarray,
    weight_decay: float,
    label_smoothing: float,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    import torch
    from torch import nn

    torch.manual_seed(50_000 + seed)
    np.random.seed(50_000 + seed)

    fit_packed = pack_graphs_to_gpu(raw_graphs, fit_idx, device)
    cal_packed = pack_graphs_to_gpu(raw_graphs, cal_idx, device)

    y_fit_smooth = ((1.0 - label_smoothing) * y_all[fit_idx] + 0.5 * label_smoothing).astype(np.float32)
    y_fit_gpu = torch.from_numpy(y_fit_smooth).to(device)
    y_cal = y_all[cal_idx].astype(np.float64)

    bs, lr = _choose_bs_and_lr(len(fit_idx))
    drop_last = (len(fit_idx) % bs == 1) and len(fit_idx) > bs
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    best_bce = float("inf")
    best_state = None
    bad = 0
    rng = np.random.default_rng(60_000 + seed)

    for ep in range(1, 65):
        model.train()
        perm_cpu = rng.permutation(fit_packed.num_mols)
        (
            perm_used_gpu,
            x_ep,
            src_ep,
            dst_ep,
            ew_ep,
            local_mol_ep,
            b_sizes,
            b_n_counts,
            b_e_counts,
            b_mol_degs,
        ) = _prepare_epoch_batches_nosync(fit_packed, perm_cpu, bs, drop_last)
        n_off = e_off = m_off = 0
        for b_sz, n_cnt, e_cnt, m_deg in zip(b_sizes, b_n_counts, b_e_counts, b_mol_degs):
            xb = x_ep[n_off : n_off + n_cnt]
            lm = local_mol_ep[n_off : n_off + n_cnt]
            sb = src_ep[e_off : e_off + e_cnt] - n_off
            db = dst_ep[e_off : e_off + e_cnt] - n_off
            ewb = ew_ep[e_off : e_off + e_cnt]
            yb = y_fit_gpu[perm_used_gpu[m_off : m_off + b_sz]]

            optimizer.zero_grad(set_to_none=True)
            out, _ = model(xb, sb, db, ewb, lm, m_deg, b_sz)
            loss = loss_fn(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            n_off += n_cnt
            e_off += e_cnt
            m_off += b_sz

        if ep >= 8 and ep % 2 == 0:
            model.eval()
            with torch.no_grad():
                zc, _ = model(
                    cal_packed.x,
                    cal_packed.src,
                    cal_packed.dst,
                    cal_packed.ew,
                    cal_packed.node_mol,
                    cal_packed.mol_n_nodes,
                    cal_packed.num_mols,
                )
                z_cal = zc.cpu().numpy().astype(np.float64)
            p_cal = np.clip(_sigmoid(z_cal), 1e-7, 1.0 - 1e-7)
            bce = float(-np.mean(y_cal * np.log(p_cal) + (1.0 - y_cal) * np.log(1.0 - p_cal)))
            if bce < best_bce - 1e-4 or best_state is None:
                best_bce = bce
                bad = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 5:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        zc, _ = model(
            cal_packed.x,
            cal_packed.src,
            cal_packed.dst,
            cal_packed.ew,
            cal_packed.node_mol,
            cal_packed.mol_n_nodes,
            cal_packed.num_mols,
        )
        za, ha = model(
            all_packed.x,
            all_packed.src,
            all_packed.dst,
            all_packed.ew,
            all_packed.node_mol,
            all_packed.mol_n_nodes,
            all_packed.num_mols,
        )
    temp = _fit_temperature_bce(zc.cpu().numpy(), y_cal)
    p_all = _sigmoid(za.cpu().numpy().astype(np.float64) / temp).astype(np.float32)
    h_all = ha.cpu().numpy().astype(np.float32)
    del fit_packed, cal_packed, y_fit_gpu, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return p_all, h_all, temp


def _fast_preprocess_manual_dev(raw_f: np.ndarray, fit_mask: np.ndarray, device: torch.device) -> np.ndarray:
    import torch

    with torch.no_grad():
        raw_t = torch.as_tensor(np.array(raw_f, dtype=np.float64, copy=True), device=device)
        x_tr = raw_t[torch.as_tensor(fit_mask, dtype=torch.bool, device=device)]
        if not torch.isfinite(raw_t).all():
            med = torch.nanmedian(x_tr, dim=0).values
            med = torch.where(torch.isfinite(med), med, torch.zeros_like(med))
            x_tr = torch.where(torch.isfinite(x_tr), x_tr, med.unsqueeze(0))
            raw_t = torch.where(torch.isfinite(raw_t), raw_t, med.unsqueeze(0))
        q = torch.quantile(x_tr, torch.tensor([0.01, 0.99], dtype=torch.float64, device=device), dim=0)
        xc, ac = torch.clamp(x_tr, q[0], q[1]), torch.clamp(raw_t, q[0], q[1])
        mu, sd = xc.mean(0, keepdim=True), xc.std(0, correction=0, keepdim=True)
        return ((ac - mu) / torch.where(sd > 1e-12, sd, torch.ones_like(sd))).cpu().numpy()


def _fit_ridge_dev(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray, lam: float, device: torch.device) -> np.ndarray:
    import torch

    with torch.no_grad():
        xt = torch.as_tensor(x_tr, dtype=torch.float64, device=device)
        yt = torch.as_tensor(y_tr, dtype=torch.float64, device=device)
        xe = torch.as_tensor(x_ev, dtype=torch.float64, device=device)
        xm, ym = xt.mean(0, keepdim=True), yt.mean(0, keepdim=True)
        xtc, ytc, xec = xt - xm, yt - ym, xe - xm
        n, d = xtc.shape
        if n <= d:
            g = xtc @ xtc.T
            chol = torch.linalg.cholesky(g + float(lam) * torch.eye(n, dtype=torch.float64, device=device))
            c = torch.cholesky_solve(ytc, chol)
            return ((xec @ xtc.T) @ c + ym).cpu().numpy()
        g = xtc.T @ xtc
        chol = torch.linalg.cholesky(g + float(lam) * torch.eye(d, dtype=torch.float64, device=device))
        w = torch.cholesky_solve(xtc.T @ ytc, chol)
        return (xec @ w + ym).cpu().numpy()


def _fit_logit_offset_bce(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    z_tr: np.ndarray,
    x_te: np.ndarray,
    z_te: np.ndarray,
    lam: float = 3000.0,
) -> np.ndarray:
    xm = x_tr.mean(0, keepdims=True)
    xc = x_tr - xm
    xtec = x_te - xm
    eig, q_mat = np.linalg.eigh(xc @ xc.T)
    keep = eig > 1e-10
    sq = np.sqrt(eig[keep])
    u_tr = q_mat[:, keep] * sq[None, :]
    u_te = (xtec @ xc.T) @ (q_mat[:, keep] / sq[None, :])
    r = u_tr.shape[1]

    def obj_grad(params: np.ndarray):
        w, b = params[:r], params[r]
        logits = z_tr + u_tr @ w + b
        p = _sigmoid(logits)
        loss = float(
            -np.sum(y_tr * np.log(np.clip(p, 1e-8, 1.0)) + (1.0 - y_tr) * np.log(np.clip(1.0 - p, 1e-8, 1.0)))
            + 0.5 * lam * np.dot(w, w)
        )
        diff = p - y_tr
        gw = u_tr.T @ diff + lam * w
        gb = float(np.sum(diff))
        return loss, np.append(gw, gb)

    res = minimize(obj_grad, np.zeros(r + 1), jac=True, method="L-BFGS-B")
    w_hat, b_hat = res.x[:r], res.x[r]
    return _sigmoid(z_te + u_te @ w_hat + b_hat)


def run_alpha_sensitivity_dataset(
    ds: str,
    canonical_cache_dir: Path,
    calib_cache_dir: Path,
    interv_cache_dir: Path,
    device_str: str,
) -> pd.DataFrame:
    """Run Table S30 score-compression and regularization sensitivity controls for one endpoint."""
    import torch

    _, CanonicalGCN, SmallCapMeanGCN = _build_canonical_models()
    dev = torch.device(device_str)
    metric, _ = metric_and_task(ds)
    t0 = time.time()
    calib_cache_dir.mkdir(parents=True, exist_ok=True)
    interv_cache_dir.mkdir(parents=True, exist_ok=True)

    sp0 = load_split(ds, 0)
    rf0 = load_features("all", ds, sp0)[0].astype(np.float64)
    g0 = [smiles_to_raw_graph(s) for s in sp0["drug"]]
    pck0 = pack_graphs_to_gpu(g0, np.arange(len(g0), dtype=np.int64), dev)
    y0 = load_labels(ds, sp0).astype(np.float64)

    rows = []
    for seed in range(5):
        sp = sp0 if seed == 0 else load_split(ds, seed)
        same = seed == 0 or (
            np.array_equal(sp["source"].to_numpy(), sp0["source"].to_numpy())
            and np.array_equal(sp["source_row_id"].to_numpy(), sp0["source_row_id"].to_numpy())
        )
        if same:
            rf, graphs, packed, y_all = rf0, g0, pck0, y0
        else:
            rf = load_features("all", ds, sp)[0].astype(np.float64)
            graphs = [smiles_to_raw_graph(s) for s in sp["drug"]]
            packed = pack_graphs_to_gpu(graphs, np.arange(len(graphs), dtype=np.int64), dev)
            y_all = load_labels(ds, sp).astype(np.float64)

        tr_mask = (sp["split"] == "train").to_numpy()
        te_mask = (sp["split"] == "test").to_numpy()
        tr_idx = np.flatnonzero(tr_mask)

        cal_path = calib_cache_dir / f"{ds}_seed{seed:03d}.npz"
        if cal_path.exists():
            zcal = np.load(cal_path, allow_pickle=False)
            p_cal = zcal["pred_calreg"].astype(np.float64)
            h_cal = zcal["h_calreg"].astype(np.float64)
        else:
            skf10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=2026 + seed)
            in_tr, in_cal = next(skf10.split(np.zeros(len(tr_idx)), y_all[tr_idx].astype(int)))
            cal_model = CanonicalGCN(dropout=0.30).to(dev)
            p_cal_f, h_cal_f, temp_cr = _train_bce_gcn(
                cal_model,
                packed,
                graphs,
                y_all,
                tr_idx[in_tr],
                tr_idx[in_cal],
                weight_decay=3e-3,
                label_smoothing=0.05,
                seed=seed,
                device=dev,
            )
            np.savez_compressed(cal_path, pred_calreg=p_cal_f, h_calreg=h_cal_f, temp=np.array(temp_cr))
            p_cal = p_cal_f.astype(np.float64)
            h_cal = h_cal_f.astype(np.float64)

        ic_path = interv_cache_dir / f"{ds}_seed{seed:03d}.npz"
        if ic_path.exists():
            iz = np.load(ic_path, allow_pickle=False)
            p_small = iz["p_small"].astype(np.float64)
            h_small = iz["h_small"].astype(np.float64)
            s_oof_tr = iz["s_oof_tr"].astype(np.float64)
        else:
            skf10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=2026 + seed)
            in_tr, in_cal = next(skf10.split(np.zeros(len(tr_idx)), y_all[tr_idx].astype(int)))
            sm_model = SmallCapMeanGCN().to(dev)
            p_small, h_small, _ = _train_bce_gcn(
                sm_model,
                packed,
                graphs,
                y_all,
                tr_idx[in_tr],
                tr_idx[in_cal],
                weight_decay=1e-2,
                label_smoothing=0.10,
                seed=100 + seed,
                device=dev,
            )

            s_oof_tr = np.zeros(len(tr_idx), dtype=np.float32)
            skf3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=7000 + seed)
            for f_id, (f_fit_rel, f_hold_rel) in enumerate(skf3.split(np.zeros(len(tr_idx)), y_all[tr_idx].astype(int))):
                f_fit = tr_idx[f_fit_rel]
                f_hold = tr_idx[f_hold_rel]
                skf_in = StratifiedKFold(n_splits=10, shuffle=True, random_state=8000 + 10 * seed + f_id)
                itr_rel, ical_rel = next(skf_in.split(np.zeros(len(f_fit)), y_all[f_fit].astype(int)))
                f_model = CanonicalGCN(dropout=0.30).to(dev)
                p_fold, _, _ = _train_bce_gcn(
                    f_model,
                    packed,
                    graphs,
                    y_all,
                    f_fit[itr_rel],
                    f_fit[ical_rel],
                    weight_decay=3e-3,
                    label_smoothing=0.05,
                    seed=200 + 10 * seed + f_id,
                    device=dev,
                )
                s_oof_tr[f_hold_rel] = p_fold[f_hold]
            np.savez_compressed(ic_path, p_small=p_small, h_small=h_small, s_oof_tr=s_oof_tr)
            p_small = p_small.astype(np.float64)
            h_small = h_small.astype(np.float64)
            s_oof_tr = s_oof_tr.astype(np.float64)

        m_std = _fast_preprocess_manual_dev(rf, tr_mask, dev)
        y_tr, y_te = y_all[tr_mask], y_all[te_mask]
        ym_all = _fit_ridge_dev(m_std[tr_mask], y_tr[:, None], m_std, 3000.0, dev)[:, 0]
        ym_te = ym_all[te_mask]
        em_te = y_te - ym_te
        rms_em = float(np.sqrt(np.mean(em_te**2)))

        h20, _, p20 = load_gnn_cache("gcn", ds, seed, sp, require_oof=False, fit_on="train")
        zcan = np.load(canonical_cache_dir / f"{ds}_seed{seed:03d}.npz", allow_pickle=False)
        p_can, h_can = zcan["pred_clean_es"].astype(np.float64), zcan["h_clean_es"].astype(np.float64)
        z_cal = _safe_logit(p_cal)

        configs = [
            ("gcn20", p20.astype(np.float64), p20[tr_mask].astype(np.float64), h20.astype(np.float64), "prob"),
            ("can_uncalib", p_can, p_can[tr_mask], h_can, "prob"),
            ("can_calibreg", p_cal, p_cal[tr_mask], h_cal, "prob"),
            ("can_smallcap_strongreg", p_small, p_small[tr_mask], h_small, "prob"),
            ("can_calibreg_T2", _sigmoid(z_cal / 2.0), _sigmoid(z_cal[tr_mask] / 2.0), h_cal, "prob"),
            ("can_calibreg_T4", _sigmoid(z_cal / 4.0), _sigmoid(z_cal[tr_mask] / 4.0), h_cal, "prob"),
            ("can_calibreg_T8", _sigmoid(z_cal / 8.0), _sigmoid(z_cal[tr_mask] / 8.0), h_cal, "prob"),
            ("can_calibreg_3foldOOF", p_cal, s_oof_tr, h_cal, "prob"),
            ("can_calibreg_LogitRes", p_cal, p_cal[tr_mask], h_cal, "logit_res"),
            ("can_calibreg_LogitBCE", p_cal, p_cal[tr_mask], h_cal, "logit_bce"),
        ]

        feat_sc = float(score_metric(y_te, np.clip(ym_te, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS), metric))
        for cname, s_all_raw, s_tr_fit_raw, h_raw, mode in configs:
            s_all = np.clip(s_all_raw, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            s_tr_fit = np.clip(s_tr_fit_raw, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            h_std = preprocess_encoder(h_raw, tr_mask).astype(np.float64)

            if mode == "prob":
                corr_te = _fit_ridge_dev(m_std[tr_mask], (y_tr - s_tr_fit)[:, None], m_std[te_mask], 3000.0, dev)[:, 0]
                gric_te = np.clip(s_all[te_mask] + corr_te, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            elif mode == "logit_res":
                z_tr_tgt = _safe_logit(np.clip(y_tr, 0.05, 0.95))
                z_tr_s = _safe_logit(s_tr_fit)
                dz_te = _fit_ridge_dev(m_std[tr_mask], (z_tr_tgt - z_tr_s)[:, None], m_std[te_mask], 3000.0, dev)[:, 0]
                gric_te = np.clip(_sigmoid(_safe_logit(s_all[te_mask]) + dz_te), PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            else:
                gric_te = np.clip(
                    _fit_logit_offset_bce(
                        m_std[tr_mask], y_tr, _safe_logit(s_tr_fit), m_std[te_mask], _safe_logit(s_all[te_mask]), 3000.0
                    ),
                    PROBABILITY_CLIP_EPS,
                    1.0 - PROBABILITY_CLIP_EPS,
                )

            xh = np.concatenate([h_std, m_std], axis=1)
            con_te = np.clip(
                _fit_ridge_dev(xh[tr_mask], y_tr[:, None], xh[te_mask], 3000.0, dev)[:, 0],
                PROBABILITY_CLIP_EPS,
                1.0 - PROBABILITY_CLIP_EPS,
            )
            eq_te = np.clip(0.5 * s_all[te_mask] + 0.5 * ym_te, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)

            sh_te = _fit_ridge_dev(m_std[tr_mask], s_tr_fit[:, None], m_std[te_mask], 3000.0, dev)[:, 0]
            sp_te = s_all[te_mask] - sh_te
            rms_sp = float(np.sqrt(np.mean(sp_te**2)))
            corr_em_sp = float(np.corrcoef(em_te, sp_te)[0, 1]) if np.std(sp_te) > 1e-12 else 0.0
            a_star = float(np.mean(em_te * sp_te) / max(np.mean(sp_te**2), 1e-12))

            rows.append(
                {
                    "dataset": ds,
                    "metric": metric,
                    "seed": seed,
                    "config": cname,
                    "tr_sc": float(score_metric(y_tr, s_tr_fit, metric)),
                    "te_gnn": float(score_metric(y_te, s_all[te_mask], metric)),
                    "te_feat": feat_sc,
                    "te_concat": float(score_metric(y_te, con_te, metric)),
                    "te_eqavg": float(score_metric(y_te, eq_te, metric)),
                    "te_gric": float(score_metric(y_te, gric_te, metric)),
                    "brier_gnn": float(brier_score_loss(y_te.astype(int), s_all[te_mask])),
                    "brier_gric": float(brier_score_loss(y_te.astype(int), gric_te)),
                    "rms_em": rms_em,
                    "rms_sperp": rms_sp,
                    "corr_em_sperp": corr_em_sp,
                    "alpha_star": a_star,
                    "pct_sat_tr": float(np.mean((s_tr_fit < 0.05) | (s_tr_fit > 0.95))),
                }
            )

    print(f"  [AlphaInterv] {ds:32s} done in {time.time() - t0:.1f}s", flush=True)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    """Parse CLI subcommands for Canonical GCN experiments."""
    import torch

    default_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("train", help="Train and cache 77-d Canonical GCN (val_es + clean_es + snapshots).")
    p_tr.add_argument("--datasets", default="all", help="Comma-separated TDC datasets or 'all'.")
    p_tr.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p_tr.add_argument("--cache-dir", type=Path, default=CACHE_ROOT / "canonical_gcn")
    p_tr.add_argument("--device", default=default_dev)

    p_an = sub.add_parser("analyze", help="Evaluate cached Canonical GCN across 22 endpoints and validation regimes.")
    p_an.add_argument("--datasets", default="all")
    p_an.add_argument("--cache-dir", type=Path, default=CACHE_ROOT / "canonical_gcn")
    p_an.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "canonical_gcn")
    p_an.add_argument("--t1-endpoint-csv", type=Path, default=RESULTS_ROOT / "val_regimes" / "t1_endpoint_means.csv")
    p_an.add_argument("--workers", type=int, default=8)

    p_al = sub.add_parser("alpha-sensitivity", help="Run Small-Clf-8 score-compression & regularization audit (Table S30).")
    p_al.add_argument("--datasets", default="all", help="Comma-separated Small-Clf-8 endpoints or 'all'.")
    p_al.add_argument("--canonical-cache-dir", type=Path, default=CACHE_ROOT / "canonical_gcn")
    p_al.add_argument("--calib-cache-dir", type=Path, default=CACHE_ROOT / "canonical_gcn_calib")
    p_al.add_argument("--interv-cache-dir", type=Path, default=CACHE_ROOT / "canonical_gcn_interv")
    p_al.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "canonical_gcn_alpha_sensitivity")
    p_al.add_argument("--device", default=default_dev)

    return parser.parse_args()


def main() -> int:
    """Dispatch Canonical GCN training, analysis, and sensitivity controls."""
    args = parse_args()
    if args.command == "train":
        datasets = parse_datasets(args.datasets)
        sizes = [(int((load_split(d, args.seeds[0])["split"] == "train").sum()), d) for d in datasets]
        sizes.sort(reverse=True)
        for _, ds in sizes:
            train_one_dataset(ds, tuple(args.seeds), args.cache_dir, args.device)
        return 0

    if args.command == "analyze":
        t0 = time.time()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        datasets = parse_datasets(args.datasets)
        sizes = [(int((load_split(d, 0)["split"] == "train").sum()), d) for d in datasets]
        sizes.sort(reverse=True)
        ordered_ds = [d for _, d in sizes]

        lgbm_map: dict[str, tuple[float, float]] = {}
        leg_map: dict[str, float] = {}
        if args.t1_endpoint_csv.exists():
            df_t1 = pd.read_csv(args.t1_endpoint_csv)
            df_full = df_t1[(df_t1["panel"] == "TDC_GCN20") & (df_t1["budget"] == "full")]
            for ds_k, grp in df_full.groupby("dataset"):
                d_def = grp[grp["model"] == "LGBM_Feat_Default"]["off_mean"]
                d_tun = grp[grp["model"] == "LGBM_Feat_Tuned"]["off_mean"]
                d_leg = grp[grp["model"] == "Upstream_Fixed"]["off_mean"]
                if len(d_def) and len(d_tun):
                    lgbm_map[str(ds_k)] = (float(d_def.iloc[0]), float(d_tun.iloc[0]))
                if len(d_leg):
                    leg_map[str(ds_k)] = float(d_leg.iloc[0])

        bench_rows = []
        sens_rows = []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(eval_one_dataset_cached, d, args.cache_dir, leg_map.get(d, np.nan)) for d in ordered_ds]
            for fut in as_completed(futs):
                b_r, s_r = fut.result()
                bench_rows.extend(b_r)
                sens_rows.extend(s_r)

        df_b = pd.DataFrame(bench_rows)
        df_b.to_csv(args.output_dir / "canonical_gcn_full_comparison_seeds.csv", index=False)

        endp = (
            df_b.groupby(["dataset", "metric"], as_index=False)
            .agg(
                n_tr=("n_tr", "mean"),
                n_val=("n_val", "mean"),
                legacy_gcn20=("legacy_gcn20", "mean"),
                tdc_official_gcn=("tdc_official_gcn", "first"),
                tdc_official_gcn_sd=("tdc_official_gcn_sd", "first"),
                canonical_gcn_val_es=("canonical_gcn_val_es", "mean"),
                canonical_gcn_val_es_sd=("canonical_gcn_val_es", "std"),
                canonical_gcn_clean_es=("canonical_gcn_clean_es", "mean"),
                canonical_gcn_clean_es_sd=("canonical_gcn_clean_es", "std"),
                feat_ridge_fixed=("feat_ridge_fixed", "mean"),
                gric_on_val_es=("gric_on_val_es", "mean"),
                gric_on_clean_es=("gric_on_clean_es", "mean"),
                equal_avg_on_val_es=("equal_avg_on_val_es", "mean"),
                equal_avg_on_clean_es=("equal_avg_on_clean_es", "mean"),
                concat_fixed_clean_es=("concat_fixed_clean_es", "mean"),
                stacking_is_fixed_clean_es=("stacking_is_fixed_clean_es", "mean"),
            )
            .sort_values("n_tr")
        )
        endp["lgbm_default"] = endp["dataset"].map(lambda k: lgbm_map.get(k, (np.nan, np.nan))[0])
        endp["lgbm_tuned_fullval"] = endp["dataset"].map(lambda k: lgbm_map.get(k, (np.nan, np.nan))[1])
        endp.to_csv(args.output_dir / "canonical_gcn_vs_tdc_leaderboard.csv", index=False)

        df_s = pd.DataFrame(sens_rows)
        endp_s = (
            df_s.groupby(["dataset", "metric", "n_val_budget", "method"], as_index=False)
            .agg(
                n_tr=("n_tr", "mean"),
                mean_score=("mean_score", "mean"),
                sd_draws=("sd_draws", "mean"),
                mean_loss=("mean_loss", "mean"),
                p90_loss=("p90_loss", "mean"),
            )
        )
        endp_s.to_csv(args.output_dir / "canonical_gcn_val_sensitivity_endpoints.csv", index=False)
        print(f"Completed Canonical GCN analysis in {time.time() - t0:.1f}s -> {args.output_dir}", flush=True)
        return 0

    if args.command == "alpha-sensitivity":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        parts_dir = args.output_dir / "parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        ds_list = SMALL_CLF_8 if args.datasets == "all" else [d.strip() for d in args.datasets.split(",") if d.strip()]
        frames = []
        for ds in ds_list:
            df = run_alpha_sensitivity_dataset(
                ds,
                args.canonical_cache_dir,
                args.calib_cache_dir,
                args.interv_cache_dir,
                args.device,
            )
            df.to_csv(parts_dir / f"{ds}.csv", index=False)
            frames.append(df)
        merged = pd.concat(frames, ignore_index=True)
        merged.to_csv(args.output_dir / "canonical_alpha_interventions.csv", index=False)
        print(f"Saved alpha-sensitivity results -> {args.output_dir / 'canonical_alpha_interventions.csv'}", flush=True)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
