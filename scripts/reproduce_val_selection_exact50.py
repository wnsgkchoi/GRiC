#!/usr/bin/env python3
"""Reproduce exact 7:1:2 Murcko-scaffold 50-draw validation-selection and PK log audits.

Manuscript coverage:
    - Main Figure 3a–c, e & Supplementary Table S31 (Panel A): Exact 7:1:2
      (val_frac=0.125) M=50 Murcko-scaffold validation-selection audit (or M=20
      on the six largest Canonical GCN cohorts) across all 22 TDC endpoints on both
      20-epoch GCN and internal 90/10 early-stopped Canonical GCN, reporting both
      70% train-only and symmetric 80% Train+Valid refits.
    - Supplementary Table S31 (Panel C): Exact 7:1:2 Murcko-scaffold 50-draw
      validation-selection audit under standard parameter-free ln(max(y, 1e-6))
      pharmacokinetic target scaling across the four positive Small-Reg-5 PK endpoints
      (VDss, Half-life, CL-Micro, CL-Hepato) for 20-epoch GCN and Canonical GCN.
    - Supplementary Table S31 (Panel B): Murcko-scaffold split diversity audit across
      22 TDC datasets and VDss / Half-life target/residual transformation curves vs
      lambda_0=3000 plateau.

Subcommands:
    exact-50draws   Run 7:1:2 Murcko-scaffold 50-draw audit on gcn20 or canonical GCN.
    pk-log-50draws  Run 7:1:2 50-draw ln(y) audit on the 4 positive PK Small-Reg-5 tasks.
    vdss-kurtosis   Run scaffold diversity audit and VDss/Half-life transform plateau checks.

Example:
    python scripts/reproduce_val_selection_exact50.py exact-50draws --backbone gcn20 --datasets all --device cuda:0
    python scripts/reproduce_val_selection_exact50.py pk-log-50draws --datasets all --device cuda:0
    python scripts/reproduce_val_selection_exact50.py vdss-kurtosis --device cuda:0
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import kurtosis, norm, spearmanr
from sklearn.model_selection import KFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import reproduce_canonical_gcn as cgcn
from gric import PROBABILITY_CLIP_EPS
from recap.data.datasets import parse_datasets
from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task
from recap.encoders.gnn import MolecularGraphEncoder, _atom_features, _mol_to_graph
from recap.eval.metrics import score_metric
from recap.paths import CACHE_ROOT, RESULTS_ROOT
from recap.preprocess.manual import preprocess_encoder

if TYPE_CHECKING:
    import torch

LAM_GRID: list[float] = sorted(list(set(list(np.logspace(2.0, 5.5, 15)) + [3000.0])))
IDX_3000: int = LAM_GRID.index(3000.0)
ALPHA_GRID: np.ndarray = np.linspace(0.0, 1.0, 11)
IDX_A05: int = 5
GIANT_DS: set[str] = {
    "ames",
    "ld50_zhu",
    "solubility_aqsoldb",
    "cyp2c9_veith",
    "cyp3a4_veith",
    "cyp2d6_veith",
}
PK_DATASETS: list[str] = [
    "vdss_lombardo",
    "half_life_obach",
    "clearance_microsome_az",
    "clearance_hepatocyte_az",
]


def resolve_m_draws(ds: str, bname: str, m_draws_arg: int) -> int:
    if m_draws_arg > 0:
        return m_draws_arg
    if bname == "canonical" and ds in GIANT_DS:
        return 20
    return 50


def get_murcko_clusters(smiles_list: list[str]) -> list[list[int]]:
    """Group molecule indices by chirality-stripped Bemis-Murcko scaffold."""
    scaf_map: dict[str, list[int]] = defaultdict(list)
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        scaf = f"__invalid_{idx}" if mol is None else MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        scaf_map[scaf].append(idx)
    return list(scaf_map.values())


def split_tiebroken_descending(
    clusters: list[list[int]], n_total: int, val_frac: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Size-descending scaffold split with seeded tie-breaking within equal-sized clusters."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(clusters))
    sorted_clusters = sorted([clusters[i] for i in order], key=len, reverse=True)
    n_tr_target = int(round(n_total * (1.0 - val_frac)))
    tr, va = [], []
    for c in sorted_clusters:
        if len(tr) + len(c) <= n_tr_target:
            tr.extend(c)
        else:
            va.extend(c)
    return np.array(tr, dtype=int), np.array(va, dtype=int)


def split_heavy_tail_scaffold(
    clusters: list[list[int]],
    n_total: int,
    val_frac: float,
    seed: int,
    max_val_cluster_frac: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep large head scaffolds in train and draw diverse scaffold-disjoint validation folds from the tail."""
    rng = np.random.default_rng(seed)
    n_val_target = int(round(n_total * val_frac))
    n_tr_target = n_total - n_val_target
    max_c = max(2, int(round(max_val_cluster_frac * n_val_target)))
    head = [c for c in clusters if len(c) > max_c]
    tail = [c for c in clusters if len(c) <= max_c]
    head.sort(key=len, reverse=True)
    perm = rng.permutation(len(tail))
    ordered = head + [tail[i] for i in perm]
    tr, va = [], []
    for c in ordered:
        if len(tr) + len(c) <= n_tr_target:
            tr.extend(c)
        else:
            va.extend(c)
    return np.array(tr, dtype=int), np.array(va, dtype=int)


def mean_max_jaccard(val_sets: list[set[int]]) -> tuple[float, float, int]:
    """Compute pairwise mean and max Jaccard overlap and unique fold count."""
    m = len(val_sets)
    jacs = []
    uniq = len({frozenset(s) for s in val_sets})
    for i in range(m):
        for j in range(i + 1, m):
            inter = len(val_sets[i] & val_sets[j])
            uni = len(val_sets[i] | val_sets[j])
            jacs.append(inter / uni if uni > 0 else 1.0)
    return float(np.mean(jacs)), float(np.max(jacs)), uniq


def _fast_preprocess_sort(rt_gpu: torch.Tensor, mask: np.ndarray, dev: torch.device) -> np.ndarray:
    import torch

    with torch.no_grad():
        rt = rt_gpu.clone()
        xt = rt[torch.as_tensor(mask, dtype=torch.bool, device=dev)]
        if not torch.isfinite(rt).all():
            med = torch.nanmedian(xt, dim=0).values
            med = torch.where(torch.isfinite(med), med, torch.zeros_like(med))
            xt = torch.where(torch.isfinite(xt), xt, med.unsqueeze(0))
            rt = torch.where(torch.isfinite(rt), rt, med.unsqueeze(0))
        xs, _ = torch.sort(xt, dim=0)
        n = xs.shape[0]

        def _q(p: float) -> torch.Tensor:
            idx = p * (n - 1)
            lo = int(idx)
            hi = min(lo + 1, n - 1)
            return xs[lo] + (idx - lo) * (xs[hi] - xs[lo])

        q01, q99 = _q(0.01), _q(0.99)
        xc, ac = torch.clamp(xt, q01, q99), torch.clamp(rt, q01, q99)
        mu, sd = xc.mean(0, keepdim=True), xc.std(0, correction=0, keepdim=True)
        return ((ac - mu) / torch.where(sd > 1e-12, sd, torch.ones_like(sd))).cpu().numpy()


def solve_all_linear_combiners_fwl(
    m_tr: np.ndarray,
    m_ev: np.ndarray,
    y_tr: np.ndarray,
    s_tr: np.ndarray,
    s_ev: np.ndarray,
    h_tr: np.ndarray,
    h_ev: np.ndarray,
    lams: list[float],
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Proposition-1 FWL single-factorization ridge solver for (Feat_Ridge, GRiC, Concat, Stacking_IS)."""
    import torch

    with torch.no_grad():
        mt = torch.as_tensor(m_tr, dtype=torch.float64, device=dev)
        me = torch.as_tensor(m_ev, dtype=torch.float64, device=dev)
        yt = torch.as_tensor(y_tr, dtype=torch.float64, device=dev)
        st = torch.as_tensor(s_tr, dtype=torch.float64, device=dev)
        se = torch.as_tensor(s_ev, dtype=torch.float64, device=dev)
        zt = torch.as_tensor(s_tr.astype(np.float32), dtype=torch.float64, device=dev)
        ze = torch.as_tensor(s_ev.astype(np.float32), dtype=torch.float64, device=dev)
        ht = torch.as_tensor(h_tr, dtype=torch.float64, device=dev)
        he = torch.as_tensor(h_ev, dtype=torch.float64, device=dev)

        m_mu = mt.mean(0, keepdim=True)
        mc = mt - m_mu
        mec = me - m_mu

        y_mu = yt.mean()
        s_mu = st.mean()
        z_mu = zt.mean()
        h_mu = ht.mean(0, keepdim=True)

        yc = yt - y_mu
        sc = st - s_mu
        zc = zt - z_mu
        hc = ht - h_mu
        hec = he - h_mu
        zec = ze - z_mu

        b_tr = torch.cat([yc[:, None], sc[:, None], zc[:, None], hc], dim=1)
        n, d = mc.shape
        d_h = ht.shape[1]
        n_lams = len(lams)
        fe_out = torch.empty((me.shape[0], n_lams), dtype=torch.float64, device=dev)
        gr_out = torch.empty((me.shape[0], n_lams), dtype=torch.float64, device=dev)
        co_out = torch.empty((me.shape[0], n_lams), dtype=torch.float64, device=dev)
        st_out = torch.empty((me.shape[0], n_lams), dtype=torch.float64, device=dev)

        eye_h = torch.eye(d_h, dtype=torch.float64, device=dev)
        if n <= d:
            gram = mc @ mc.T
            kev = mec @ mc.T
            diag_idx = torch.arange(n, device=dev)
            for j, lam in enumerate(lams):
                lam_f = float(lam)
                buf = gram.clone()
                buf[diag_idx, diag_idx] += lam_f
                chol = torch.linalg.cholesky(buf)
                c_mat = torch.cholesky_solve(b_tr, chol)
                sb_mat = lam_f * c_mat
                r_ev = kev @ c_mat

                fe_j = y_mu + r_ev[:, 0]
                fe_out[:, j] = fe_j
                gr_out[:, j] = se + fe_j - (s_mu + r_ev[:, 1])

                sy = sb_mat[:, 0]
                sz = sb_mat[:, 2]
                wz = (zc @ sy) / (zc @ sz + lam_f)
                st_out[:, j] = fe_j + (zec - r_ev[:, 2]) * wz

                sh_mat = sb_mat[:, 3:]
                ah = hc.T @ sh_mat + lam_f * eye_h
                wh = torch.linalg.solve(ah, hc.T @ sy)
                co_out[:, j] = fe_j + (hec - r_ev[:, 3:]) @ wh
        else:
            cov = mc.T @ mc
            mtb = mc.T @ b_tr
            diag_idx = torch.arange(d, device=dev)
            for j, lam in enumerate(lams):
                lam_f = float(lam)
                buf = cov.clone()
                buf[diag_idx, diag_idx] += lam_f
                chol = torch.linalg.cholesky(buf)
                w_mat = torch.cholesky_solve(mtb, chol)
                sb_mat = b_tr - mc @ w_mat
                r_ev = mec @ w_mat

                fe_j = y_mu + r_ev[:, 0]
                fe_out[:, j] = fe_j
                gr_out[:, j] = se + fe_j - (s_mu + r_ev[:, 1])

                sy = sb_mat[:, 0]
                sz = sb_mat[:, 2]
                wz = (zc @ sy) / (zc @ sz + lam_f)
                st_out[:, j] = fe_j + (zec - r_ev[:, 2]) * wz

                sh_mat = sb_mat[:, 3:]
                ah = hc.T @ sh_mat + lam_f * eye_h
                wh = torch.linalg.solve(ah, hc.T @ sy)
                co_out[:, j] = fe_j + (hec - r_ev[:, 3:]) @ wh

        return fe_out.cpu().numpy(), gr_out.cpu().numpy(), co_out.cpu().numpy(), st_out.cpu().numpy()


@dataclass
class RawGraph8:
    x: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    ew: np.ndarray


def smiles_to_raw_graph8(smiles: str) -> RawGraph8:
    """Convert SMILES to an 8-d Kipf-Welling normalized graph matching PyG GCNConv."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        return RawGraph8(
            x=np.zeros((1, 8), dtype=np.float32),
            src=np.array([0], dtype=np.int64),
            dst=np.array([0], dtype=np.int64),
            ew=np.array([1.0], dtype=np.float32),
        )
    n = mol.GetNumAtoms()
    x = np.asarray([_atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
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
    inv_sqrt = 1.0 / np.sqrt(deg)
    ew = (inv_sqrt[src] * inv_sqrt[dst]).astype(np.float32)
    return RawGraph8(x=x, src=src, dst=dst, ew=ew)


def _make_fast_20ep_gcn(in_dim: int = 8, hidden_dim: int = 128):
    import torch
    from torch import nn

    class Fast20epGCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.lin1 = nn.Linear(in_dim, hidden_dim, bias=False)
            self.bias1 = nn.Parameter(torch.zeros(hidden_dim))
            self.lin2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.bias2 = nn.Parameter(torch.zeros(hidden_dim))
            self.head = nn.Linear(hidden_dim, 1)

        @staticmethod
        def _gcn_prop(x, lin, bias, src, dst, ew):
            h = lin(x)
            out = torch.zeros_like(h)
            out.index_add_(0, dst, h[src] * ew.unsqueeze(-1))
            return torch.relu(out + bias)

        def forward(self, x, src, dst, ew, local_mol, mol_deg, num_mols):
            x = self._gcn_prop(x, self.lin1, self.bias1, src, dst, ew)
            x = self._gcn_prop(x, self.lin2, self.bias2, src, dst, ew)
            g_sum = torch.zeros((num_mols, self.hidden_dim), device=x.device, dtype=x.dtype)
            g_sum.index_add_(0, local_mol, x)
            h = g_sum / mol_deg.unsqueeze(-1)
            out = self.head(h).squeeze(-1)
            return out, h

    return Fast20epGCN()


def verify_20ep_equivalence(dev: torch.device) -> None:
    """Verify Fast20epGCN forward and gradient parity against PyG MolecularGraphEncoder."""
    import torch
    from torch_geometric.loader import DataLoader

    sp = load_split("dili", 0)
    y = load_labels("dili", sp)
    smis = sp["drug"].astype(str).tolist()[:32]
    pyg_graphs = [_mol_to_graph(s, float(yv)) for s, yv in zip(smis, y[:32])]
    pyg_batch = next(iter(DataLoader(pyg_graphs, batch_size=32, shuffle=False))).to(dev)

    raw8 = [smiles_to_raw_graph8(s) for s in smis]
    packed = cgcn.pack_graphs_to_gpu(raw8, np.arange(32, dtype=np.int64), dev)

    torch.manual_seed(0)
    pyg_mod = MolecularGraphEncoder(8, 128, "regression", "gcn", n_layers=2).to(dev)
    fast_mod = _make_fast_20ep_gcn(8, 128).to(dev)
    with torch.no_grad():
        fast_mod.lin1.weight.copy_(pyg_mod.conv1.lin.weight)
        fast_mod.bias1.copy_(pyg_mod.conv1.bias)
        fast_mod.lin2.weight.copy_(pyg_mod.conv2.lin.weight)
        fast_mod.bias2.copy_(pyg_mod.conv2.bias)
        fast_mod.head.weight.copy_(pyg_mod.head.weight)
        fast_mod.head.bias.copy_(pyg_mod.head.bias)

    pyg_mod.eval()
    fast_mod.eval()
    with torch.no_grad():
        out_pyg, h_pyg = pyg_mod(pyg_batch)
        out_fast, h_fast = fast_mod(
            packed.x, packed.src, packed.dst, packed.ew, packed.node_mol, packed.mol_n_nodes, packed.num_mols
        )
    diff_out = float((out_pyg - out_fast).abs().max().item())
    diff_h = float((h_pyg - h_fast).abs().max().item())

    pyg_mod.train()
    fast_mod.train()
    pyg_mod.zero_grad()
    fast_mod.zero_grad()
    op, _ = pyg_mod(pyg_batch)
    op.mean().backward()
    of, _ = fast_mod(
        packed.x, packed.src, packed.dst, packed.ew, packed.node_mol, packed.mol_n_nodes, packed.num_mols
    )
    of.mean().backward()
    grad_diffs = [
        float((pyg_mod.conv1.lin.weight.grad - fast_mod.lin1.weight.grad).abs().max().item()),
        float((pyg_mod.conv1.bias.grad - fast_mod.bias1.grad).abs().max().item()),
        float((pyg_mod.conv2.lin.weight.grad - fast_mod.lin2.weight.grad).abs().max().item()),
        float((pyg_mod.conv2.bias.grad - fast_mod.bias2.grad).abs().max().item()),
        float((pyg_mod.head.weight.grad - fast_mod.head.weight.grad).abs().max().item()),
        float((pyg_mod.head.bias.grad - fast_mod.head.bias.grad).abs().max().item()),
    ]
    max_g = max(grad_diffs)
    print(f"[Fast20epGCN EQUIVALENCE GATE] out_diff={diff_out:.3e} | h_diff={diff_h:.3e} | grad_diff={max_g:.3e}", flush=True)
    if diff_out >= 1e-5 or diff_h >= 1e-5 or max_g >= 1e-5:
        raise AssertionError(f"Fast20epGCN parity failed: out={diff_out}, h={diff_h}, grad={max_g}")


def train_fast_20ep_gcn(
    all_packed: cgcn.PackedGraphSet,
    raw_graphs: list[RawGraph8],
    y_all: np.ndarray,
    fit_idx: np.ndarray,
    is_clf: bool,
    seed: int,
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Train 20-epoch 8-d GCN on ``fit_idx`` and return predictions and embeddings for all molecules."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    fit_packed = cgcn.pack_graphs_to_gpu(raw_graphs, fit_idx, dev)
    y_fit_gpu = torch.from_numpy(y_all[fit_idx].astype(np.float32)).to(dev)

    model = _make_fast_20ep_gcn(8, 128).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss() if is_clf else nn.MSELoss()
    bs = 128
    rng = np.random.default_rng(seed + 500)

    for _ in range(20):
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
        ) = cgcn._prepare_epoch_batches_nosync(fit_packed, perm_cpu, bs, False)
        n_off = e_off = m_off = 0
        for b_sz, n_cnt, e_cnt, m_deg in zip(b_sizes, b_n_counts, b_e_counts, b_mol_degs):
            xb = x_ep[n_off : n_off + n_cnt]
            lm = local_mol_ep[n_off : n_off + n_cnt]
            sb = src_ep[e_off : e_off + e_cnt] - n_off
            db = dst_ep[e_off : e_off + e_cnt] - n_off
            ewb = ew_ep[e_off : e_off + e_cnt]
            yb = y_fit_gpu[perm_used_gpu[m_off : m_off + b_sz]]
            opt.zero_grad(set_to_none=True)
            out, _ = model(xb, sb, db, ewb, lm, m_deg, b_sz)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            n_off += n_cnt
            e_off += e_cnt
            m_off += b_sz

    model.eval()
    with torch.no_grad():
        out_all, h_all = model(
            all_packed.x, all_packed.src, all_packed.dst, all_packed.ew, all_packed.node_mol, all_packed.mol_n_nodes, all_packed.num_mols
        )
        p = torch.sigmoid(out_all) if is_clf else out_all
        p_np = p.cpu().numpy().astype(np.float64)
        h_np = h_all.cpu().numpy().astype(np.float64)
    del fit_packed, y_fit_gpu, model, opt
    return p_np, h_np


def build_exact_50_splits(ds: str, ds_idx: int, m_draws: int) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Build M unique scaffold-disjoint (train, valid) splits at exact 7:1:2 validation size."""
    _, task = metric_and_task(ds)
    is_clf = task == "classification"
    sp = load_split(ds, 0)
    y_all = load_labels(ds, sp).astype(np.float64)
    tv_idx = np.flatnonzero(sp["split"].isin(["train", "valid"]).to_numpy())
    n_tv = len(tv_idx)
    n_val_target = int(round(0.125 * n_tv))
    clusters = [[int(tv_idx[i]) for i in c] for c in get_murcko_clusters(sp.iloc[tv_idx]["drug"].tolist())]

    draws: list[tuple[np.ndarray, np.ndarray]] = []
    seen: set[frozenset[int]] = set()
    attempt = 0
    while len(draws) < m_draws and attempt < 4000:
        attempt += 1
        seed = 30000 + ds_idx * 1000 + attempt
        tr_arr, va_arr = split_heavy_tail_scaffold(clusters, n_tv, 0.125, seed)
        if len(tr_arr) + len(va_arr) != n_tv:
            continue
        if len(set(tr_arr.tolist()) & set(va_arr.tolist())) != 0:
            continue
        if abs(len(va_arr) - n_val_target) > 2:
            continue
        if is_clf:
            yv, yt = y_all[va_arr], y_all[tr_arr]
            if not (np.any(yv > 0.5) and np.any(yv < 0.5) and np.sum(yt > 0.5) >= 5 and np.sum(yt < 0.5) >= 5):
                continue
        fs = frozenset(va_arr.tolist())
        if fs in seen:
            continue
        seen.add(fs)
        draws.append((tr_arr, va_arr))

    if len(draws) != m_draws:
        raise RuntimeError(f"{ds}: generated only {len(draws)}/{m_draws} splits")
    mn_j, mx_j, n_u = mean_max_jaccard([set(va.tolist()) for _, va in draws])
    if n_u != m_draws or mn_j > 0.35:
        raise RuntimeError(f"{ds}: scaffold diversity check failed (n_uniq={n_u}, mean_jac={mn_j:.3f})")

    info = {
        "n_tv": float(n_tv),
        "n_val_target": float(n_val_target),
        "n_val_off_seed0": float((sp["split"] == "valid").sum()),
        "val_size_mean": float(np.mean([len(va) for _, va in draws])),
        "mean_jaccard": float(mn_j),
        "max_jaccard": float(mx_j),
    }
    return draws, info


def _clip_if(arr: np.ndarray, is_clf: bool) -> np.ndarray:
    return np.clip(arr, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if is_clf else arr


def _loss_vec(y_true: np.ndarray, pred_mat: np.ndarray, is_clf: bool, metric: str) -> np.ndarray:
    p = _clip_if(pred_mat, is_clf)
    if is_clf or metric == "spearman":
        return np.mean((y_true[:, None] - p) ** 2, axis=0)
    return np.mean(np.abs(y_true[:, None] - p), axis=0)


def fit_stage1_for_split(
    bname: str,
    all_packed,
    raw_graphs: list,
    y_all: np.ndarray,
    fit_idx: np.ndarray,
    is_clf: bool,
    metric: str,
    seed: int,
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    if bname == "gcn20":
        return train_fast_20ep_gcn(all_packed, raw_graphs, y_all, fit_idx, is_clf, seed, dev)

    if is_clf:
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=2026 + (seed % 100))
        itr, iva = next(skf.split(np.zeros(len(fit_idx)), y_all[fit_idx].astype(int)))
    else:
        kf = KFold(n_splits=10, shuffle=True, random_state=2026 + (seed % 100))
        itr, iva = next(kf.split(np.zeros(len(fit_idx))))
    m_ces, mu_c, sd_c, _ = cgcn.train_gcn_with_es(
        all_packed,
        raw_graphs,
        y_all,
        fit_idx[itr],
        fit_idx[iva],
        is_clf,
        metric,
        100 + seed,
        dev,
        max_epochs=100,
        min_epochs=16,
        eval_every=4,
        patience_checks=6,
        snapshot_epochs=(),
    )
    p_raw, h_raw = cgcn.predict_packed(m_ces, all_packed, is_clf, mu_c, sd_c, want_emb=True)
    del m_ces
    return p_raw.astype(np.float64), h_raw.astype(np.float64)


def run_exact50_dataset(
    ds: str,
    bname: str,
    dev: torch.device,
    m_draws_arg: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run exact 7:1:2 Murcko-scaffold 50-draw audit on one TDC endpoint."""
    import torch

    t0 = time.time()
    all_ds = parse_datasets("all")
    ds_idx = all_ds.index(ds)
    m_draws = resolve_m_draws(ds, bname, m_draws_arg)
    metric, task = metric_and_task(ds)
    is_clf = task == "classification"
    higher = metric != "mae"

    sp = load_split(ds, 0)
    y_all = load_labels(ds, sp).astype(np.float64)
    rf = load_features("all", ds, sp)[0].astype(np.float64)
    rf_gpu = torch.as_tensor(np.array(rf, dtype=np.float64, copy=True), device=dev)
    del rf
    smiles_all = sp["drug"].astype(str).tolist()
    tv_idx = np.flatnonzero(sp["split"].isin(["train", "valid"]).to_numpy())
    te_mask = sp["split"].eq("test").to_numpy()
    tv_mask = ~te_mask
    y_te = y_all[te_mask]

    draws, split_info = build_exact_50_splits(ds, ds_idx, m_draws)
    raw_graphs = [smiles_to_raw_graph8(s) for s in smiles_all] if bname == "gcn20" else [cgcn.smiles_to_raw_graph(s) for s in smiles_all]
    all_packed = cgcn.pack_graphs_to_gpu(raw_graphs, np.arange(len(smiles_all), dtype=np.int64), dev)

    s_tv_raw, h_tv_raw = fit_stage1_for_split(bname, all_packed, raw_graphs, y_all, tv_idx, is_clf, metric, 700 + ds_idx, dev)
    s_tv = _clip_if(s_tv_raw, is_clf)
    m_std_tv = _fast_preprocess_sort(rf_gpu, tv_mask, dev)
    h_std_tv = preprocess_encoder(h_tv_raw, tv_mask).astype(np.float64)

    tv_fe_te, tv_gr_te, tv_co_te, tv_st_te = solve_all_linear_combiners_fwl(
        m_std_tv[tv_mask],
        m_std_tv[te_mask],
        y_all[tv_mask],
        s_tv[tv_mask],
        s_tv[te_mask],
        h_std_tv[tv_mask],
        h_std_tv[te_mask],
        LAM_GRID,
        dev,
    )

    def make_valw_mat(s_vec: np.ndarray, ry_mat: np.ndarray) -> np.ndarray:
        return np.concatenate([a * s_vec[:, None] + (1.0 - a) * ry_mat for a in ALPHA_GRID], axis=1)

    tv_vw2_te = make_valw_mat(s_tv[te_mask], tv_fe_te)
    tv_vw1_te = np.column_stack([a * s_tv[te_mask] + (1.0 - a) * tv_fe_te[:, IDX_3000] for a in ALPHA_GRID])

    tv_mats = {
        "GRiC": (tv_gr_te, IDX_3000),
        "Feat_Ridge": (tv_fe_te, IDX_3000),
        "Concat": (tv_co_te, IDX_3000),
        "Stacking_IS": (tv_st_te, IDX_3000),
        "ValW_1D": (tv_vw1_te, IDX_A05),
        "ValW_2D": (tv_vw2_te, IDX_A05 * len(LAM_GRID) + IDX_3000),
    }

    draw_rows: list[dict] = []
    families = ("GRiC", "Feat_Ridge", "Concat", "Stacking_IS", "ValW_1D", "ValW_2D")
    val_store = {m: {f: [] for f in families} for m in ("train_only", "tv_refit")}
    te_curve_tr = {f: [] for f in families}

    for d_i, (tr_arr, va_arr) in enumerate(draws):
        tr_m = np.zeros(len(y_all), dtype=bool)
        tr_m[tr_arr] = True
        va_m = np.zeros(len(y_all), dtype=bool)
        va_m[va_arr] = True
        ev_m = va_m | te_mask

        s_raw, h_raw = fit_stage1_for_split(bname, all_packed, raw_graphs, y_all, tr_arr, is_clf, metric, 5000 + ds_idx * 100 + d_i, dev)
        s_d = _clip_if(s_raw, is_clf)
        m_std = _fast_preprocess_sort(rf_gpu, tr_m, dev)
        h_std = preprocess_encoder(h_raw, tr_m).astype(np.float64)

        fe_ev, gr_ev, co_ev, st_ev = solve_all_linear_combiners_fwl(
            m_std[tr_m], m_std[ev_m], y_all[tr_m], s_d[tr_m], s_d[ev_m], h_std[tr_m], h_std[ev_m], LAM_GRID, dev
        )

        va_in_ev = va_m[ev_m]
        te_in_ev = te_mask[ev_m]
        vw2_ev = make_valw_mat(s_d[ev_m], fe_ev)
        vw1_ev = np.column_stack([a * s_d[ev_m] + (1.0 - a) * fe_ev[:, IDX_3000] for a in ALPHA_GRID])

        ev_mats = {
            "GRiC": (gr_ev, IDX_3000),
            "Feat_Ridge": (fe_ev, IDX_3000),
            "Concat": (co_ev, IDX_3000),
            "Stacking_IS": (st_ev, IDX_3000),
            "ValW_1D": (vw1_ev, IDX_A05),
            "ValW_2D": (vw2_ev, IDX_A05 * len(LAM_GRID) + IDX_3000),
        }

        y_va_d = y_all[va_m]
        for fam in families:
            mat_ev, fix_idx = ev_mats[fam]
            n_cand = mat_ev.shape[1]
            v_mat = mat_ev[va_in_ev]
            t_mat = mat_ev[te_in_ev]

            vc = np.array([float(score_metric(y_va_d, _clip_if(v_mat[:, j], is_clf), metric)) for j in range(n_cand)])
            tc = np.array([float(score_metric(y_te, _clip_if(t_mat[:, j], is_clf), metric)) for j in range(n_cand)])
            tl = _loss_vec(y_te, t_mat, is_clf, metric)

            j_best = int(np.argmax(vc)) if higher else int(np.argmin(vc))
            val_store["train_only"][fam].append(vc)
            val_store["tv_refit"][fam].append(vc)
            te_curve_tr[fam].append(tc)

            if fam in ("GRiC", "Feat_Ridge", "Concat", "Stacking_IS"):
                p_lam, p_alp = LAM_GRID[j_best], (1.0 if fam == "GRiC" else np.nan)
            elif fam == "ValW_1D":
                p_lam, p_alp = 3000.0, float(ALPHA_GRID[j_best])
            else:
                a_i, l_i = divmod(j_best, len(LAM_GRID))
                p_lam, p_alp = LAM_GRID[l_i], float(ALPHA_GRID[a_i])

            exc1 = 100.0 * (float(tl[j_best]) - float(tl[fix_idx])) / max(float(tl[fix_idx]), 1e-12)
            draw_rows.append(
                {
                    "dataset": ds,
                    "backbone": bname,
                    "mode": "train_only",
                    "family": fam,
                    "metric": metric,
                    "task": task,
                    "draw_id": d_i,
                    "n_tr": int(len(tr_arr)),
                    "n_val": int(len(va_arr)),
                    "picked_idx": j_best,
                    "picked_lam": p_lam,
                    "picked_alpha": p_alp,
                    "fixed_test_off": float(tc[fix_idx]),
                    "tuned_test_off": float(tc[j_best]),
                    "fixed_test_loss": float(tl[fix_idx]),
                    "tuned_test_loss": float(tl[j_best]),
                    "exc_loss_pct": exc1,
                }
            )

            tv_mat, tv_fix = tv_mats[fam]
            tv_tc_j = float(score_metric(y_te, _clip_if(tv_mat[:, j_best], is_clf), metric))
            tv_tc_f = float(score_metric(y_te, _clip_if(tv_mat[:, tv_fix], is_clf), metric))
            tv_tl_j = float(_loss_vec(y_te, tv_mat[:, j_best : j_best + 1], is_clf, metric)[0])
            tv_tl_f = float(_loss_vec(y_te, tv_mat[:, tv_fix : tv_fix + 1], is_clf, metric)[0])
            exc2 = 100.0 * (tv_tl_j - tv_tl_f) / max(tv_tl_f, 1e-12)
            draw_rows.append(
                {
                    "dataset": ds,
                    "backbone": bname,
                    "mode": "tv_refit",
                    "family": fam,
                    "metric": metric,
                    "task": task,
                    "draw_id": d_i,
                    "n_tr": int(split_info["n_tv"]),
                    "n_val": int(len(va_arr)),
                    "picked_idx": j_best,
                    "picked_lam": p_lam,
                    "picked_alpha": p_alp,
                    "fixed_test_off": tv_tc_f,
                    "tuned_test_off": tv_tc_j,
                    "fixed_test_loss": tv_tl_f,
                    "tuned_test_loss": tv_tl_j,
                    "exc_loss_pct": exc2,
                }
            )

    df_draws = pd.DataFrame(draw_rows)
    sum_rows: list[dict] = []
    for mode in ("train_only", "tv_refit"):
        for fam in families:
            sub = df_draws[(df_draws["mode"] == mode) & (df_draws["family"] == fam)]
            val_mat = np.vstack(val_store[mode][fam])
            picked_idx = sub["picked_idx"].to_numpy(dtype=int)

            if mode == "train_only":
                tc_mat = np.vstack(te_curve_tr[fam])
                te_curve_ref = tc_mat.mean(axis=0)
            else:
                tv_mat, _ = tv_mats[fam]
                te_curve_ref = np.array([float(score_metric(y_te, _clip_if(tv_mat[:, j], is_clf), metric)) for j in range(tv_mat.shape[1])])

            delta_true = float(np.max(te_curve_ref) - np.median(te_curve_ref)) if higher else float(np.median(te_curve_ref) - np.min(te_curve_ref))
            top3 = set(np.argsort(te_curve_ref)[-3:].tolist() if higher else np.argsort(te_curve_ref)[:3].tolist())
            sigma_val = float(np.mean(np.std(val_mat, axis=0)))
            nsr = float(sigma_val / max(delta_true, 1e-6))

            rhos = []
            for d_i in range(m_draws):
                vc = val_mat[d_i]
                tc_d = tc_mat[d_i] if mode == "train_only" else te_curve_ref
                if np.std(vc) > 1e-12 and np.std(tc_d) > 1e-12:
                    r = spearmanr(vc, tc_d).statistic
                    if np.isfinite(r):
                        rhos.append(float(r))
            p_top3 = float(np.mean([j in top3 for j in picked_idx]))

            fix_arr = sub["fixed_test_off"].to_numpy()
            tun_arr = sub["tuned_test_off"].to_numpy()
            exc_arr = sub["exc_loss_pct"].to_numpy()
            p_worse = float(np.mean(tun_arr < fix_arr - 1e-12)) if higher else float(np.mean(tun_arr > fix_arr + 1e-12))
            lams_picked = sub["picked_lam"].to_numpy()
            decades = float(np.log10(np.max(lams_picked)) - np.log10(np.min(lams_picked)))

            sum_rows.append(
                {
                    "dataset": ds,
                    "backbone": bname,
                    "mode": mode,
                    "family": fam,
                    "task": task,
                    "metric": metric,
                    "n_tv": int(split_info["n_tv"]),
                    "n_val_target": int(split_info["n_val_target"]),
                    "n_val_off_seed0": int(split_info["n_val_off_seed0"]),
                    "val_size_mean": float(split_info["val_size_mean"]),
                    "n_uniq_draws": m_draws,
                    "mean_jaccard": float(split_info["mean_jaccard"]),
                    "fixed_mean": float(np.mean(fix_arr)),
                    "tuned_mean": float(np.mean(tun_arr)),
                    "tuned_sd": float(np.std(tun_arr)),
                    "tuned_p10": float(np.percentile(tun_arr, 10 if higher else 90)),
                    "mean_exc_loss_pct": float(np.mean(exc_arr)),
                    "med_exc_loss_pct": float(np.median(exc_arr)),
                    "p90_exc_loss_pct": float(np.percentile(exc_arr, 90)),
                    "p_worse_fix": p_worse,
                    "lambda_decades": decades,
                    "n_distinct_lams": int(len(set(lams_picked.tolist()))),
                    "sigma_val": sigma_val,
                    "delta_true": delta_true,
                    "nsr": nsr,
                    "val_test_rho": float(np.mean(rhos)) if rhos else 0.0,
                    "p_top3": p_top3,
                }
            )

    del all_packed, rf_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  [EXACT{m_draws:02d} {bname:9s}] {ds:30s} n_val={int(split_info['val_size_mean']):4d} done in {time.time() - t0:.1f}s", flush=True)
    return pd.DataFrame(sum_rows), df_draws


def run_pk_log_dataset(ds: str, bname: str, dev: torch.device) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run exact 7:1:2 50-draw ln(max(y, 1e-6)) audit for one positive PK Small-Reg-5 endpoint."""
    import torch

    t0 = time.time()
    all_ds = parse_datasets("all")
    ds_idx = all_ds.index(ds)
    metric, task = metric_and_task(ds)
    assert metric == "spearman" and task == "regression"

    sp = load_split(ds, 0)
    y_raw = load_labels(ds, sp).astype(np.float64)
    y_log = np.log(np.clip(y_raw, 1e-6, None))
    rf = load_features("all", ds, sp)[0].astype(np.float64)
    rf_gpu = torch.as_tensor(np.array(rf, dtype=np.float64, copy=True), device=dev)
    del rf

    smiles_all = sp["drug"].astype(str).tolist()
    tv_idx = np.flatnonzero(sp["split"].isin(["train", "valid"]).to_numpy())
    te_mask = sp["split"].eq("test").to_numpy()
    tv_mask = ~te_mask
    y_te_raw = y_raw[te_mask]
    y_te_log = y_log[te_mask]

    draws, split_info = build_exact_50_splits(ds, ds_idx, 50)
    raw_graphs = [smiles_to_raw_graph8(s) for s in smiles_all] if bname == "gcn20" else [cgcn.smiles_to_raw_graph(s) for s in smiles_all]
    all_packed = cgcn.pack_graphs_to_gpu(raw_graphs, np.arange(len(smiles_all), dtype=np.int64), dev)

    s_tv, h_tv_raw = fit_stage1_for_split(bname, all_packed, raw_graphs, y_log, tv_idx, False, metric, 700 + ds_idx, dev)
    m_std_tv = _fast_preprocess_sort(rf_gpu, tv_mask, dev)
    h_std_tv = preprocess_encoder(h_tv_raw, tv_mask).astype(np.float64)

    tv_fe_te, tv_gr_te, tv_co_te, tv_st_te = solve_all_linear_combiners_fwl(
        m_std_tv[tv_mask], m_std_tv[te_mask], y_log[tv_mask], s_tv[tv_mask], s_tv[te_mask], h_std_tv[tv_mask], h_std_tv[te_mask], LAM_GRID, dev
    )

    def make_valw_mat(s_vec: np.ndarray, ry_mat: np.ndarray) -> np.ndarray:
        return np.concatenate([a * s_vec[:, None] + (1.0 - a) * ry_mat for a in ALPHA_GRID], axis=1)

    tv_vw2_te = make_valw_mat(s_tv[te_mask], tv_fe_te)
    tv_mats = {
        "GRiC": (tv_gr_te, IDX_3000),
        "Feat_Ridge": (tv_fe_te, IDX_3000),
        "Concat": (tv_co_te, IDX_3000),
        "Stacking_IS": (tv_st_te, IDX_3000),
        "ValW_2D": (tv_vw2_te, IDX_A05 * len(LAM_GRID) + IDX_3000),
    }

    families = ("GRiC", "Feat_Ridge", "Concat", "Stacking_IS", "ValW_2D")
    draw_rows: list[dict] = []
    val_store = {f: [] for f in families}

    for d_i, (tr_arr, va_arr) in enumerate(draws):
        tr_m = np.zeros(len(y_log), dtype=bool)
        tr_m[tr_arr] = True
        va_m = np.zeros(len(y_log), dtype=bool)
        va_m[va_arr] = True
        ev_m = va_m | te_mask

        s_d, h_raw = fit_stage1_for_split(bname, all_packed, raw_graphs, y_log, tr_arr, False, metric, 5000 + ds_idx * 100 + d_i, dev)
        m_std = _fast_preprocess_sort(rf_gpu, tr_m, dev)
        h_std = preprocess_encoder(h_raw, tr_m).astype(np.float64)

        fe_ev, gr_ev, co_ev, st_ev = solve_all_linear_combiners_fwl(
            m_std[tr_m], m_std[ev_m], y_log[tr_m], s_d[tr_m], s_d[ev_m], h_std[tr_m], h_std[ev_m], LAM_GRID, dev
        )
        va_in_ev = va_m[ev_m]
        vw2_ev = make_valw_mat(s_d[ev_m], fe_ev)
        ev_mats = {"GRiC": gr_ev, "Feat_Ridge": fe_ev, "Concat": co_ev, "Stacking_IS": st_ev, "ValW_2D": vw2_ev}

        y_va_log = y_log[va_m]
        y_va_raw = y_raw[va_m]
        for fam in families:
            mat_ev = ev_mats[fam]
            v_mat = mat_ev[va_in_ev]
            n_cand = mat_ev.shape[1]
            vc_rho = np.array([float(score_metric(y_va_raw, v_mat[:, j], metric)) for j in range(n_cand)])
            vc_mse = np.mean((y_va_log[:, None] - v_mat) ** 2, axis=0)
            val_store[fam].append(vc_rho)

            j_rho = int(np.argmax(vc_rho))
            j_mse = int(np.argmin(vc_mse))

            tv_mat, tv_fix = tv_mats[fam]
            te_mse_curve = np.mean((y_te_log[:, None] - tv_mat) ** 2, axis=0)
            te_rho_curve = np.array([float(score_metric(y_te_raw, tv_mat[:, j], metric)) for j in range(tv_mat.shape[1])])

            for sel_tag, j_pick in [("val_rho", j_rho), ("val_mse", j_mse)]:
                if fam == "ValW_2D":
                    _, l_i = divmod(j_pick, len(LAM_GRID))
                    p_lam = float(LAM_GRID[l_i])
                else:
                    p_lam = float(LAM_GRID[j_pick])
                fix_rho = float(te_rho_curve[tv_fix])
                tun_rho = float(te_rho_curve[j_pick])
                fix_mse = float(te_mse_curve[tv_fix])
                tun_mse = float(te_mse_curve[j_pick])
                exc_mse = 100.0 * (tun_mse - fix_mse) / max(fix_mse, 1e-12)
                draw_rows.append(
                    {
                        "dataset": ds,
                        "backbone": bname,
                        "sel_metric": sel_tag,
                        "family": fam,
                        "draw_id": d_i,
                        "n_val": int(len(va_arr)),
                        "picked_idx": j_pick,
                        "picked_lam": p_lam,
                        "fixed_test_off": fix_rho,
                        "tuned_test_off": tun_rho,
                        "fixed_test_mse": fix_mse,
                        "tuned_test_mse": tun_mse,
                        "exc_mse_pct": exc_mse,
                    }
                )

    df_draws = pd.DataFrame(draw_rows)
    sum_rows = []
    for fam in families:
        tv_mat, _ = tv_mats[fam]
        te_mse_curve = np.mean((y_te_log[:, None] - tv_mat) ** 2, axis=0)
        te_rho_curve = np.array([float(score_metric(y_te_raw, tv_mat[:, j], metric)) for j in range(tv_mat.shape[1])])
        opt_lam_mse = (
            float(LAM_GRID[int(np.argmin(te_mse_curve))])
            if fam != "ValW_2D"
            else float(LAM_GRID[int(np.argmin(te_mse_curve)) % len(LAM_GRID)])
        )
        opt_lam_rho = (
            float(LAM_GRID[int(np.argmax(te_rho_curve))])
            if fam != "ValW_2D"
            else float(LAM_GRID[int(np.argmax(te_rho_curve)) % len(LAM_GRID)])
        )

        delta_true = float(np.max(te_rho_curve) - np.median(te_rho_curve))
        val_mat_rho = np.vstack(val_store[fam])
        sigma_val = float(np.mean(np.std(val_mat_rho, axis=0)))
        nsr = float(sigma_val / max(delta_true, 1e-6))

        for sel_tag in ("val_rho", "val_mse"):
            sub = df_draws[(df_draws["family"] == fam) & (df_draws["sel_metric"] == sel_tag)]
            exc = sub["exc_mse_pct"].to_numpy()
            sum_rows.append(
                {
                    "dataset": ds,
                    "backbone": bname,
                    "sel_metric": sel_tag,
                    "family": fam,
                    "n_val": int(split_info["n_val_target"]),
                    "opt_lam_mse": opt_lam_mse,
                    "opt_lam_rho": opt_lam_rho,
                    "fixed_rho": float(sub["fixed_test_off"].mean()),
                    "tuned_rho": float(sub["tuned_test_off"].mean()),
                    "p_worse_rho": float(np.mean(sub["tuned_test_off"] < sub["fixed_test_off"] - 1e-12)),
                    "mean_exc_mse": float(np.mean(exc)),
                    "med_exc_mse": float(np.median(exc)),
                    "p10_exc_mse": float(np.percentile(exc, 10)),
                    "p90_exc_mse": float(np.percentile(exc, 90)),
                    "p_worse_mse": float(np.mean(sub["tuned_test_mse"] > sub["fixed_test_mse"] + 1e-12)),
                    "nsr_rho": nsr,
                }
            )

    del all_packed, rf_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[PK_LOG {bname:6s}] {ds:25s} done in {time.time() - t0:.1f}s", flush=True)
    return pd.DataFrame(sum_rows), df_draws


def _fast_preprocess_manual_dev(raw_f: np.ndarray, fit_mask: np.ndarray, dev: torch.device) -> np.ndarray:
    import torch

    with torch.no_grad():
        raw_t = torch.as_tensor(np.array(raw_f, dtype=np.float64, copy=True), device=dev)
        x_tr = raw_t[torch.as_tensor(fit_mask, dtype=torch.bool, device=dev)]
        if not torch.isfinite(raw_t).all():
            med = torch.nanmedian(x_tr, dim=0).values
            med = torch.where(torch.isfinite(med), med, torch.zeros_like(med))
            x_tr = torch.where(torch.isfinite(x_tr), x_tr, med.unsqueeze(0))
            raw_t = torch.where(torch.isfinite(raw_t), raw_t, med.unsqueeze(0))
        q = torch.quantile(x_tr, torch.tensor([0.01, 0.99], dtype=torch.float64, device=dev), dim=0)
        xc, ac = torch.clamp(x_tr, q[0], q[1]), torch.clamp(raw_t, q[0], q[1])
        mu, sd = xc.mean(0, keepdim=True), xc.std(0, correction=0, keepdim=True)
        return ((ac - mu) / torch.where(sd > 1e-12, sd, torch.ones_like(sd))).cpu().numpy()


def _fit_ridge_multi_dev(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray, lams: list[float], dev: torch.device) -> np.ndarray:
    import torch

    with torch.no_grad():
        xt = torch.as_tensor(x_tr, dtype=torch.float64, device=dev)
        yt = torch.as_tensor(y_tr, dtype=torch.float64, device=dev)
        xe = torch.as_tensor(x_ev, dtype=torch.float64, device=dev)
        xm, ym = xt.mean(0, keepdim=True), yt.mean(0, keepdim=True)
        xtc, ytc, xec = xt - xm, yt - ym, xe - xm
        n, d = xtc.shape
        out = torch.empty((xe.shape[0], ytc.shape[1], len(lams)), dtype=torch.float64, device=dev)
        if n <= d:
            g = xtc @ xtc.T
            kev = xec @ xtc.T
            for j, lam in enumerate(lams):
                chol = torch.linalg.cholesky(g + float(lam) * torch.eye(n, dtype=torch.float64, device=dev))
                c = torch.cholesky_solve(ytc, chol)
                out[:, :, j] = kev @ c + ym
        else:
            cov = xtc.T @ xtc
            rhs = xtc.T @ ytc
            for j, lam in enumerate(lams):
                chol = torch.linalg.cholesky(cov + float(lam) * torch.eye(d, dtype=torch.float64, device=dev))
                w = torch.cholesky_solve(rhs, chol)
                out[:, :, j] = xec @ w + ym
        return out.cpu().numpy()


def run_scaffold_diversity_audit(output_dir: Path) -> pd.DataFrame:
    """Audit Murcko-scaffold cluster sizes and unique 7:1:2 validation folds across 22 TDC sets."""
    datasets = parse_datasets("all")
    rows = []
    m_draws = 20
    for ds in datasets:
        sp0 = load_split(ds, 0)
        tv_mask = sp0["split"].isin(["train", "valid"]).to_numpy()
        tv_smiles = sp0.loc[tv_mask, "drug"].tolist()
        n_tv = len(tv_smiles)
        n_val_off = int((sp0["split"] == "valid").sum())
        clusters = get_murcko_clusters(tv_smiles)
        sizes = sorted([len(c) for c in clusters], reverse=True)
        n_singleton = sum(1 for s in sizes if s == 1)

        off_vals = []
        for s in range(5):
            sps = load_split(ds, s)
            va_ids = set(sps.loc[sps["split"] == "valid", "source_row_id"].astype(int).tolist())
            off_vals.append(va_ids)
        off_mn, _, off_u = mean_max_jaccard(off_vals)

        tb_vals = [set(split_tiebroken_descending(clusters, n_tv, 0.125, 1000 + m)[1].tolist()) for m in range(m_draws)]
        tb_mn, tb_mx, tb_u = mean_max_jaccard(tb_vals)

        ht_vals = [set(split_heavy_tail_scaffold(clusters, n_tv, 0.125, 2000 + m)[1].tolist()) for m in range(m_draws)]
        ht_mn, ht_mx, ht_u = mean_max_jaccard(ht_vals)

        rows.append(
            {
                "dataset": ds,
                "n_tv": n_tv,
                "n_val_off": n_val_off,
                "n_scaffolds": len(clusters),
                "top3_scaf": str(sizes[:3]),
                "pct_singleton_scaf": round(100.0 * n_singleton / len(clusters), 1),
                "off5_mean_jac": round(off_mn, 3),
                "off5_uniq": off_u,
                "tiebreak20_mean_jac": round(tb_mn, 3),
                "tiebreak20_max_jac": round(tb_mx, 3),
                "tiebreak20_uniq": tb_u,
                "heavytail20_mean_jac": round(ht_mn, 3),
                "heavytail20_max_jac": round(ht_mx, 3),
                "heavytail20_uniq": ht_u,
            }
        )
    df = pd.DataFrame(rows).sort_values("n_tv")
    df.to_csv(output_dir / "scaffold_split_diversity_audit.csv", index=False)
    return df


def run_vdss_kurtosis_plateau(canonical_cache_dir: Path, output_dir: Path, dev: torch.device) -> pd.DataFrame:
    """Evaluate raw, log(y), and train-only Rank-Gauss transforms vs lambda=3000 plateau (Table S31 Panel B)."""
    lam_grid = np.logspace(1.5, 5.5, 17)
    lam_grid = np.array(
        sorted(list(set(np.round(lam_grid, 4)) | {30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0}))
    )

    records = []
    for ds in ("vdss_lombardo", "half_life_obach", "clearance_microsome_az", "lipophilicity_astrazeneca"):
        metric, _ = metric_and_task(ds)
        for backbone in ("gcn20", "canonical_clean"):
            for seed in range(5):
                sp = load_split(ds, seed)
                y_raw = load_labels(ds, sp).astype(np.float64)
                rf = load_features("all", ds, sp)[0].astype(np.float64)
                tr_mask = sp["split"].isin(["train", "valid"]).to_numpy() if backbone == "gcn20" else (sp["split"] == "train").to_numpy()
                te_mask = (sp["split"] == "test").to_numpy()
                m_std = _fast_preprocess_manual_dev(rf, tr_mask, dev)

                if backbone == "gcn20":
                    try:
                        _, _, s_raw = load_gnn_cache("gcn_trainval", ds, seed, sp, require_oof=False, fit_on="trainval")
                    except Exception:
                        tr_mask = (sp["split"] == "train").to_numpy()
                        m_std = _fast_preprocess_manual_dev(rf, tr_mask, dev)
                        _, _, s_raw = load_gnn_cache("gcn", ds, seed, sp, require_oof=False, fit_on="train")
                    s_raw = s_raw.astype(np.float64)
                else:
                    z = np.load(canonical_cache_dir / f"{ds}_seed{seed:03d}.npz", allow_pickle=False)
                    s_raw = z["pred_clean_es"].astype(np.float64)

                transforms: list[tuple[str, np.ndarray, np.ndarray, object]] = [("raw", y_raw, s_raw, None)]
                if np.min(y_raw[tr_mask]) > 0:
                    eps_pos = max(1e-3, float(np.percentile(y_raw[tr_mask], 0.5)) * 0.25)
                    transforms.append(
                        (
                            "log_y",
                            np.log(np.clip(y_raw, eps_pos, None)),
                            np.log(np.clip(s_raw, eps_pos, None)),
                            lambda z_pred: np.exp(z_pred),
                        )
                    )

                y_tr_sorted = np.sort(y_raw[tr_mask])
                n_tr = len(y_tr_sorted)
                z_grid = norm.ppf((np.arange(1, n_tr + 1) - 0.5) / n_tr)
                y_qg = np.interp(y_raw, y_tr_sorted, z_grid)
                s_qg = np.interp(s_raw, y_tr_sorted, z_grid)
                transforms.append(("rank_gauss", y_qg, s_qg, lambda z_arr, yg=y_tr_sorted, zg=z_grid: np.interp(z_arr, zg, yg)))

                for t_name, y_t, s_t, inv_fn in transforms:
                    kurt_tr = float(kurtosis(y_t[tr_mask], fisher=True))
                    r_tr = (y_t[tr_mask] - s_t[tr_mask])[:, None]
                    g_te_all = _fit_ridge_multi_dev(m_std[tr_mask], r_tr, m_std[te_mask], list(lam_grid), dev)[:, 0, :]
                    for j, lam in enumerate(lam_grid):
                        pred_t = s_t[te_mask] + g_te_all[:, j]
                        pred_eval = inv_fn(pred_t) if inv_fn is not None else pred_t
                        sc = float(score_metric(y_raw[te_mask], pred_eval, metric))
                        mse_t = float(np.mean((y_t[te_mask] - pred_t) ** 2))
                        records.append(
                            {
                                "dataset": ds,
                                "metric": metric,
                                "backbone": backbone,
                                "transform": t_name,
                                "seed": seed,
                                "kurtosis_train": kurt_tr,
                                "lambda": float(lam),
                                "test_official": sc,
                                "test_mse_space": mse_t,
                            }
                        )

    df = pd.DataFrame(records)
    df.to_csv(output_dir / "exp3_vdss_kurtosis_plateau.csv", index=False)
    return df


def parse_args() -> argparse.Namespace:
    """Parse CLI subcommands for exact 7:1:2 validation-selection and PK log audits."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ex = sub.add_parser("exact-50draws", help="Run exact 7:1:2 Murcko-scaffold 50-draw audit (Fig 3a-c,e, Table S31 Panel A).")
    p_ex.add_argument("--backbone", choices=("gcn20", "canonical"), default="gcn20")
    p_ex.add_argument("--datasets", default="all")
    p_ex.add_argument("--m-draws", type=int, default=0, help="Override draw count (default: 50, or 20 on 6 largest Canonical sets).")
    p_ex.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "val_selection_exact50")
    p_ex.add_argument("--device", default="cuda:0")
    p_ex.add_argument("--verify-only", action="store_true")

    p_pk = sub.add_parser("pk-log-50draws", help="Run exact 7:1:2 50-draw ln(y) PK audit (Table S31 Panel C).")
    p_pk.add_argument("--datasets", default="all", help="Comma-separated PK endpoints or 'all'.")
    p_pk.add_argument("--backbones", nargs="+", choices=("gcn20", "canonical"), default=["gcn20", "canonical"])
    p_pk.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "pk_log_exact50")
    p_pk.add_argument("--device", default="cuda:0")

    p_vk = sub.add_parser("vdss-kurtosis", help="Run scaffold diversity audit and VDss/Half-life transform checks (Table S31 Panel B).")
    p_vk.add_argument("--canonical-cache-dir", type=Path, default=CACHE_ROOT / "canonical_gcn")
    p_vk.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "vdss_kurtosis")
    p_vk.add_argument("--device", default="cuda:0")

    return parser.parse_args()


def main() -> int:
    """Dispatch exact 50-draw validation-selection and PK transform audits."""
    args = parse_args()
    import torch

    RDLogger.DisableLog("rdApp.*")
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    if args.command == "exact-50draws":
        if args.verify_only:
            verify_20ep_equivalence(dev)
            return 0
        args.output_dir.mkdir(parents=True, exist_ok=True)
        tag = "gcn20" if args.backbone == "gcn20" else "can"
        sums, draws = [], []
        for ds in parse_datasets(args.datasets):
            df_s, df_d = run_exact50_dataset(ds, args.backbone, dev, args.m_draws)
            sums.append(df_s)
            draws.append(df_d)
        df_sum = pd.concat(sums, ignore_index=True)
        df_draws = pd.concat(draws, ignore_index=True)
        df_sum.to_csv(args.output_dir / f"exp_exact_nval_50draws_{tag}_summary.csv", index=False)
        df_draws.to_csv(args.output_dir / f"exp_exact_nval_50draws_{tag}_draws.csv", index=False)
        print(f"Saved {tag} exact-50draws summary ({len(df_sum)} rows) -> {args.output_dir}", flush=True)
        return 0

    if args.command == "pk-log-50draws":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        ds_list = PK_DATASETS if args.datasets == "all" else [d.strip() for d in args.datasets.split(",") if d.strip()]
        sums, draws = [], []
        for ds in ds_list:
            for bb in args.backbones:
                df_s, df_d = run_pk_log_dataset(ds, bb, dev)
                sums.append(df_s)
                draws.append(df_d)
        df_sum = pd.concat(sums, ignore_index=True)
        df_draws = pd.concat(draws, ignore_index=True)
        df_sum.to_csv(args.output_dir / "pk_log_exact50_summary.csv", index=False)
        df_draws.to_csv(args.output_dir / "pk_log_exact50_draws.csv", index=False)
        print(f"Saved PK ln(y) summary ({len(df_sum)} rows) -> {args.output_dir}", flush=True)
        return 0

    if args.command == "vdss-kurtosis":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        run_scaffold_diversity_audit(args.output_dir)
        df_vk = run_vdss_kurtosis_plateau(args.canonical_cache_dir, args.output_dir, dev)
        print(f"Saved VDss kurtosis audit ({len(df_vk)} rows) -> {args.output_dir}", flush=True)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
