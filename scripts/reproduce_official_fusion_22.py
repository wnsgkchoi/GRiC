#!/usr/bin/env python3
"""Reproduce 22-endpoint Official FH-GNN and Official MLFGNN benchmarks and symmetric Train+Valid refits.

Manuscript coverage:
    - Main Table 3, Supplementary Table S29 & Figure S5: Full 22-endpoint TDC ADMET
      benchmarks (5 seeds) for pinned upstream Official FH-GNN and Official MLFGNN
      under 70% validation early stopping, fixed final epochs, symmetric 80%
      Train+Valid refits at validation-selected best_epoch, and frozen IS GRiC add-on.

Prerequisites:
    - Upstream FH-GNN repository (e.g., shuoliu0-0/FH-GNN at commit
      5c2a47bf8c93bb8fd1c533d2c531e08a73b1a6df) passed via ``--upstream-fhgnn``.
    - Upstream MLFGNN repository (at commit e18d45f8ee2d1b33aca8244d9b3888c8e785527e)
      passed via ``--upstream-mlfgnn``.

Subcommands:
    fhgnn           Run 100-epoch Official FH-GNN val-ES & ep100 across TDC datasets.
    fhgnn-tv-refit  Run symmetric 80% Train+Valid refit using best_epoch from fhgnn.
    mlfgnn          Run 50-epoch Official MLFGNN val-ES & ep50 across TDC datasets.
    mlfgnn-tv-refit Run symmetric 80% Train+Valid refit using best_epoch from mlfgnn.

Example:
    python scripts/reproduce_official_fusion_22.py fhgnn --upstream-fhgnn /path/to/FH-GNN --datasets all
    python scripts/reproduce_official_fusion_22.py fhgnn-tv-refit --upstream-fhgnn /path/to/FH-GNN
    python scripts/reproduce_official_fusion_22.py mlfgnn --upstream-mlfgnn /path/to/MLFGNN --datasets all
    python scripts/reproduce_official_fusion_22.py mlfgnn-tv-refit --upstream-mlfgnn /path/to/MLFGNN
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import math
import os
from pathlib import Path
import sys
import time
import types
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdFingerprintGenerator

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gric import DEFAULT_RIDGE_ALPHA, PROBABILITY_CLIP_EPS
from recap.data.datasets import parse_datasets
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.eval.metrics import score_metric
from recap.paths import CACHE_ROOT, RESULTS_ROOT

MLFGNN_DEFAULTS = dict(
    dataset_type="classification",
    task_num=1,
    fp_Linear_dim=512,
    dropout_FPN=0.05,
    cuda=True,
    hidden_size=300,
    fp_type="mixed",
    hidden_dim=1024,
    GAT_ratio=0.5,
    in_features=57,
    bond_features_dim=13,
    output_features=110,
    dropout_gnn_ratio=0.5,
    leaky_alpha=0.01,
    elu_alpha=1.0,
    N=3,
    h=19,
    dropout_attn=0.5,
    dropout_feedforward=0.05,
    d_model=1824,
    lambda_attention=0.5,
    trainable_lambda=True,
    N_dense=2,
    scale_norm="DyT",
    number_layer=2,
    molecule_layer_number=2,
)

_SYM_LIST = ["B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Se", "Br", "Te", "I", "At", "other"]


def _fit_gric_is_addon(
    ds: str,
    sp: pd.DataFrame,
    y_all: np.ndarray,
    fit_idx: np.ndarray,
    te_idx: np.ndarray,
    p_fit: np.ndarray,
    p_te: np.ndarray,
    is_clf: bool,
) -> np.ndarray:
    """Fit closed-form IS GRiC residual corrector on ``fit_idx`` at lambda_0=3000."""
    rf = load_features("all", ds, sp)[0].astype(np.float64)
    xm_raw = rf[fit_idx]
    med = np.nanmedian(xm_raw, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    rf = np.where(np.isfinite(rf), rf, med[None, :])
    q1, q99 = np.quantile(rf[fit_idx], [0.01, 0.99], axis=0)
    rc = np.clip(rf, q1, q99)
    mu, sd = rc[fit_idx].mean(0, keepdims=True), rc[fit_idx].std(0, keepdims=True)
    m_std = (rc - mu) / np.where(sd > 1e-12, sd, 1.0)
    fit_mean = m_std[fit_idx].mean(0, keepdims=True)
    xt = m_std[fit_idx] - fit_mean
    xe = m_std[te_idx] - fit_mean
    res_fit = y_all[fit_idx] - p_fit
    rm = float(res_fit.mean())
    n, d = xt.shape
    if n <= d:
        c = np.linalg.solve(xt @ xt.T + DEFAULT_RIDGE_ALPHA * np.eye(n), res_fit - rm)
        p_gric = p_te + (xe @ xt.T) @ c + rm
    else:
        w = np.linalg.solve(xt.T @ xt + DEFAULT_RIDGE_ALPHA * np.eye(d), xt.T @ (res_fit - rm))
        p_gric = p_te + xe @ w + rm
    if is_clf:
        p_gric = np.clip(p_gric, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
    return p_gric


def _batch_chunks(indices: np.ndarray, batch_size: int = 64, shuffle: bool = False, rng=None) -> list[np.ndarray]:
    order = rng.permutation(indices) if shuffle else indices
    chunks = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle and len(chunks) > 1 and len(chunks[-1]) == 1:
        last = chunks.pop()
        chunks[-1] = np.r_[chunks[-1], last]
    return chunks


# ---------------------------------------------------------------------------
# Official FH-GNN
# ---------------------------------------------------------------------------


def _load_upstream_fhgnn(upstream_dir: Path):
    upstream_dir = Path(upstream_dir).resolve()
    if not upstream_dir.is_dir():
        raise FileNotFoundError(f"Upstream FH-GNN directory not found: {upstream_dir}")
    if str(upstream_dir) not in sys.path:
        sys.path.insert(0, str(upstream_dir))
    RDLogger.DisableLog("rdApp.*")
    import featurization as fh_feat
    import fhgnn as fh_model
    import loader as fh_loader

    return fh_feat, fh_loader, fh_model


def _apply_minimal_fh_patches(fh_feat, fh_loader) -> None:
    """In-memory adapter for unseen categories and 0-bond salts (no-op on clean graphs)."""

    def fixed_onek(value, choices):
        vec = [0] * len(choices)
        idx = choices.index(value) if value in choices else (len(choices) - 1)
        vec[idx] = 1
        return vec

    fh_feat.onek_encoding_unk = fixed_onek
    fh_loader.onek_encoding_unk = fixed_onek

    orig_himol = fh_loader.HiMolGraph

    def safe_himol(smi: str):
        orig_empty = fh_loader.torch.empty

        def safe_empty(shape, *a, **kw):
            if shape == (0,):
                return orig_empty((0, 98), *a, **kw)
            return orig_empty(shape, *a, **kw)

        fh_loader.torch.empty = safe_empty
        try:
            return orig_himol(smi)
        finally:
            fh_loader.torch.empty = orig_empty

    fh_loader.HiMolGraph = safe_himol


class _FastCachedBatchMolGraph:
    """Exact algebraic equivalent of FH-GNN BatchMolGraph using precomputed tensor slices."""

    def __init__(self, cached_items: list[tuple], fp_fdim: int):
        import torch

        self.n_atoms = 1
        self.n_bonds = 1
        self.a_scope = []
        self.b_scope = []
        f_atoms_l = [torch.zeros((1, 89), dtype=torch.float32)]
        f_bonds_l = [torch.zeros((1, 98), dtype=torch.float32)]
        a2b: list[list[int]] = [[]]
        b2a_l = [torch.zeros(1, dtype=torch.long)]
        b2revb_l = [torch.zeros(1, dtype=torch.long)]
        fp_l = []

        for fa_t, fb_t, g_a2b, b2a_t, b2revb_t, fp_t, n_a, n_b in cached_items:
            f_atoms_l.append(fa_t)
            f_bonds_l.append(fb_t)
            off_b = self.n_bonds
            off_a = self.n_atoms
            for a_list in g_a2b:
                a2b.append([b + off_b for b in a_list])
            b2a_l.append(b2a_t + off_a)
            b2revb_l.append(b2revb_t + off_b)
            self.a_scope.append((off_a, n_a))
            self.b_scope.append((off_b, n_b))
            self.n_atoms += n_a
            self.n_bonds += n_b
            fp_l.append(fp_t)

        self.max_num_bonds = max(1, max(len(x) for x in a2b))
        self.f_atoms = torch.cat(f_atoms_l, dim=0)
        self.f_bonds = torch.cat(f_bonds_l, dim=0)
        a2b_arr = np.zeros((self.n_atoms, self.max_num_bonds), dtype=np.int64)
        for idx_a, lst in enumerate(a2b):
            if lst:
                a2b_arr[idx_a, : len(lst)] = lst
        self.a2b = torch.from_numpy(a2b_arr)
        self.b2a = torch.cat(b2a_l, dim=0)
        self.b2revb = torch.cat(b2revb_l, dim=0)
        self.fp_x = torch.cat(fp_l, dim=0) if fp_l else torch.empty((0, fp_fdim), dtype=torch.float32)

    def get_components(self, atom_messages: bool = False):
        return self.f_atoms, self.f_bonds, self.a2b, self.b2a, self.b2revb, self.a_scope, self.b_scope


def _to_fast_item(g) -> tuple:
    import torch

    fa_t = torch.tensor(g.f_atoms, dtype=torch.float32)
    fb_t = torch.tensor(g.f_bonds, dtype=torch.float32) if g.n_bonds > 0 else torch.empty((0, 98), dtype=torch.float32)
    b2a_t = torch.tensor(g.b2a, dtype=torch.long) if g.n_bonds > 0 else torch.empty((0,), dtype=torch.long)
    b2revb_t = torch.tensor(g.b2revb, dtype=torch.long) if g.n_bonds > 0 else torch.empty((0,), dtype=torch.long)
    fp_t = g.fp_x.detach().cpu().to(torch.float32)
    return (fa_t, fb_t, g.a2b, b2a_t, b2revb_t, fp_t, int(g.n_atoms), int(g.n_bonds))


def _fast_fhgnn_encode(fh_model, encoder, mol_graph):
    import torch
    import torch.nn.functional as F

    f_atoms, f_bonds, a2b, b2a, b2revb, a_scope, _ = mol_graph.get_components()
    dev = encoder.device
    f_atoms = f_atoms.to(dev)
    f_bonds = f_bonds.to(dev)
    a2b = a2b.to(dev)
    b2a = b2a.to(dev)
    b2revb = b2revb.to(dev)

    inputs = encoder.W_i(f_bonds)
    message = encoder.act_func(inputs)

    for _ in range(encoder.depth - 1):
        nei_a_message = fh_model.index_select_ND(message, a2b)
        a_message = nei_a_message.sum(dim=1)
        rev_message = message[b2revb]
        message = a_message[b2a] - rev_message
        message = encoder.W_h(message)
        message = encoder.act_func(inputs + message)
        message = encoder.dropout_layer(message)

    nei_a_message = fh_model.index_select_ND(message, a2b)
    a_message = nei_a_message.sum(dim=1)
    a_input = torch.cat([f_atoms, a_message], dim=1)
    atom_hiddens = encoder.dropout_layer(encoder.act_func(encoder.W_o(a_input)))

    n_mols = len(a_scope)
    sizes = [s for _, s in a_scope]
    max_na = max([s for s in sizes] + [1])
    h_pad = torch.zeros((n_mols, max_na, encoder.hidden_size), device=dev, dtype=atom_hiddens.dtype)
    valid_mask = torch.zeros((n_mols, max_na), device=dev, dtype=torch.bool)
    for i, (a_start, a_size) in enumerate(a_scope):
        if a_size > 0:
            h_pad[i, :a_size] = atom_hiddens.narrow(0, a_start, a_size)
            valid_mask[i, :a_size] = True

    q_proj = encoder.W_a(h_pad)
    att_logits = torch.bmm(q_proj, h_pad.transpose(1, 2))
    att_logits = att_logits.masked_fill(~valid_mask.unsqueeze(1), -1e9)
    att_w = F.softmax(att_logits, dim=-1)
    att_h = encoder.dropout_layer(encoder.act_func(encoder.W_b(torch.bmm(att_w, h_pad))))

    sizes_t = torch.tensor(sizes, device=dev, dtype=atom_hiddens.dtype)
    denom = sizes_t.clamp(min=1.0).unsqueeze(-1)
    mol_vecs = ((h_pad + att_h) * valid_mask.unsqueeze(-1)).sum(dim=1) / denom
    if (sizes_t == 0).any():
        zero_vec = encoder.cached_zero_vector.unsqueeze(0).expand(n_mols, -1)
        mol_vecs = torch.where((sizes_t == 0).unsqueeze(-1), zero_vec, mol_vecs)
    return mol_vecs


@contextmanager
def _upstream_graph_source(fh_feat, mol_graphs: dict):
    with (
        patch.object(fh_feat, "open", lambda *_a, **_k: io.BytesIO(), create=True),
        patch.object(fh_feat, "pickle", SimpleNamespace(load=lambda _h: mol_graphs)),
    ):
        yield


def _verify_fhgnn_equivalence(fh_feat, fh_loader, fh_model, dev) -> None:
    import torch

    sp0 = load_split("dili", 0)
    uniq = sp0["drug"].astype(str).unique().tolist()[:32]
    mg = {s: fh_loader.HiMolGraph(s) for s in uniq}
    fi = {s: _to_fast_item(g) for s, g in mg.items()}

    torch.manual_seed(0)
    m = fh_model.FHGNN("equiv", atom_fdim=89, bond_fdim=98, fp_fdim=6338, hidden_size=512, depth=7, device=dev, out_dim=1).to(dev)
    m.eval()
    sub = [str(s) for s in uniq[:16]]
    with torch.no_grad(), _upstream_graph_source(fh_feat, mg):
        ref_b = fh_feat.BatchMolGraph([[s] for s in sub], 89, 98, 6338, "equiv")
        out_ref = m.mlp(m.feature_fusion(torch.stack([m.encoder(ref_b), m.mlp_fp(ref_b.fp_x.to(dev))], dim=0)))

        fast_b = _FastCachedBatchMolGraph([fi[s] for s in sub], 6338)
        out_fast = m.mlp(
            m.feature_fusion(torch.stack([_fast_fhgnn_encode(fh_model, m.encoder, fast_b), m.mlp_fp(fast_b.fp_x.to(dev))], dim=0))
        )

    fwd_diff = float((out_ref - out_fast).abs().max().item())
    for mod in m.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    if hasattr(m.mlp, "dropout") and isinstance(m.mlp.dropout, list):
        m.mlp.dropout = [0.0] * len(m.mlp.dropout)
    m.train()
    m.zero_grad()
    out_r = m.mlp(m.feature_fusion(torch.stack([m.encoder(ref_b), m.mlp_fp(ref_b.fp_x.to(dev))], dim=0))).mean()
    out_r.backward()
    grads_ref = [p.grad.detach().clone() for p in m.parameters() if p.grad is not None]

    m.zero_grad()
    out_f = m.mlp(
        m.feature_fusion(torch.stack([_fast_fhgnn_encode(fh_model, m.encoder, fast_b), m.mlp_fp(fast_b.fp_x.to(dev))], dim=0))
    ).mean()
    out_f.backward()
    grads_fast = [p.grad.detach().clone() for p in m.parameters() if p.grad is not None]

    grad_diff = max(float((a - b).abs().max().item()) for a, b in zip(grads_ref, grads_fast))
    print(f"[FH-GNN EQUIVALENCE GATE] forward max_abs_diff={fwd_diff:.3e} | grad max_abs_diff={grad_diff:.3e}", flush=True)
    if fwd_diff >= 1e-5 or grad_diff >= 1e-4:
        raise AssertionError(f"FH-GNN equivalence failed: fwd={fwd_diff:.3e}, grad={grad_diff:.3e}")
    del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _predict_fhgnn(fh_model, model, smiles_all: np.ndarray, fast_items: dict, indices: np.ndarray, is_clf: bool, dev) -> np.ndarray:
    import torch

    with torch.no_grad():
        model.eval()
        preds = []
        for idx in _batch_chunks(indices, batch_size=128, shuffle=False):
            b = _FastCachedBatchMolGraph([fast_items[str(smiles_all[i])] for i in idx], 6338)
            lx = _fast_fhgnn_encode(fh_model, model.encoder, b)
            fx = model.mlp_fp(b.fp_x.to(dev))
            out = model.mlp(model.feature_fusion(torch.stack([lx, fx], dim=0))).reshape(-1)
            preds.append((torch.sigmoid(out) if is_clf else out).cpu().numpy())
        return np.concatenate(preds).astype(np.float64)


def run_fhgnn_dataset(
    ds: str,
    seeds: list[int],
    fh_feat,
    fh_loader,
    fh_model,
    dev,
) -> pd.DataFrame:
    """Train 100-epoch Official FH-GNN val-ES & ep100 on one dataset."""
    import torch

    metric, task = metric_and_task(ds)
    is_clf = task == "classification"
    higher = metric != "mae"
    t0 = time.time()

    sp0 = load_split(ds, seeds[0])
    mol_graphs = {s: fh_loader.HiMolGraph(s) for s in sp0["drug"].astype(str).unique()}
    fast_items = {s: _to_fast_item(g) for s, g in mol_graphs.items()}
    del mol_graphs

    rows = []
    for seed in seeds:
        t_s = time.time()
        sp = load_split(ds, seed)
        for s in sp["drug"].astype(str).unique():
            if s not in fast_items:
                fast_items[s] = _to_fast_item(fh_loader.HiMolGraph(s))

        smiles_all = sp["drug"].astype(str).to_numpy()
        y_all = load_labels(ds, sp).astype(np.float64)
        tr_idx = np.flatnonzero((sp["split"] == "train").to_numpy())
        va_idx = np.flatnonzero((sp["split"] == "valid").to_numpy())
        te_idx = np.flatnonzero((sp["split"] == "test").to_numpy())
        y_va, y_te = y_all[va_idx], y_all[te_idx]

        torch.manual_seed(42 + seed)
        np.random.seed(42 + seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42 + seed)

        model = fh_model.FHGNN("gric_22", atom_fdim=89, bond_fdim=98, fp_fdim=6338, hidden_size=512, depth=7, device=dev, out_dim=1).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        rng = np.random.default_rng(1000 + seed)
        y_gpu = torch.from_numpy(y_all.astype(np.float64)).to(dev)

        best_val = -float("inf") if higher else float("inf")
        best_state = None
        best_ep = 100

        for ep in range(1, 101):
            model.train()
            for idx in _batch_chunks(tr_idx, batch_size=64, shuffle=True, rng=rng):
                b = _FastCachedBatchMolGraph([fast_items[smiles_all[i]] for i in idx], 6338)
                opt.zero_grad(set_to_none=True)
                lx = _fast_fhgnn_encode(fh_model, model.encoder, b)
                fx = model.mlp_fp(b.fp_x.to(dev))
                out = model.mlp(model.feature_fusion(torch.stack([lx, fx], dim=0))).reshape(-1)
                yb = y_gpu[torch.from_numpy(idx).to(dev)]
                if is_clf:
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(out.double(), yb)
                else:
                    loss = torch.mean((out.double() - yb) ** 2)
                loss.backward()
                opt.step()

            if ep >= 10 and (ep % 5 == 0 or ep == 100):
                p_va = _predict_fhgnn(fh_model, model, smiles_all, fast_items, va_idx, is_clf, dev)
                if is_clf:
                    p_va = np.clip(p_va, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                vsc = float(score_metric(y_va, p_va, metric))
                improved = (vsc > best_val + 1e-6) if higher else (vsc < best_val - 1e-6)
                if improved or best_state is None:
                    best_val = vsc
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        p_te_100 = _predict_fhgnn(fh_model, model, smiles_all, fast_items, te_idx, is_clf, dev)
        p_tr_100 = _predict_fhgnn(fh_model, model, smiles_all, fast_items, tr_idx, is_clf, dev)
        if is_clf:
            p_te_100 = np.clip(p_te_100, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            p_tr_100 = np.clip(p_tr_100, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
        sc_100 = float(score_metric(y_te, p_te_100, metric))

        model.load_state_dict(best_state)
        p_te_ves = _predict_fhgnn(fh_model, model, smiles_all, fast_items, te_idx, is_clf, dev)
        p_tr_ves = _predict_fhgnn(fh_model, model, smiles_all, fast_items, tr_idx, is_clf, dev)
        if is_clf:
            p_te_ves = np.clip(p_te_ves, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            p_tr_ves = np.clip(p_tr_ves, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
        sc_ves = float(score_metric(y_te, p_te_ves, metric))

        for tag, ptr, pte, b_ep, sc_base in [
            ("val_es", p_tr_ves, p_te_ves, best_ep, sc_ves),
            ("ep100", p_tr_100, p_te_100, 100, sc_100),
        ]:
            p_gric = _fit_gric_is_addon(ds, sp, y_all, tr_idx, te_idx, ptr, pte, is_clf)
            sc_gric = float(score_metric(y_te, p_gric, metric))
            rows.append(
                {
                    "dataset": ds,
                    "task": task,
                    "metric": metric,
                    "seed": seed,
                    "ckpt": tag,
                    "best_epoch": b_ep,
                    "fhgnn_score": sc_base,
                    "fhgnn_plus_gric_is": sc_gric,
                    "addon_delta": (sc_gric - sc_base) if higher else (sc_base - sc_gric),
                }
            )

        del model, opt, y_gpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"    [FH-GNN] {ds:30s} seed={seed} ves={sc_ves:.4f}(ep{best_ep}) ep100={sc_100:.4f} ({time.time() - t_s:.1f}s)", flush=True)

    print(f"  [FH-GNN DONE] {ds:30s} in {time.time() - t0:.1f}s", flush=True)
    return pd.DataFrame(rows)


def run_fhgnn_tv_dataset(
    ds: str,
    seeds: list[int],
    ep_map: dict[tuple[str, int], int],
    fh_loader,
    fh_model,
    dev,
) -> pd.DataFrame:
    """Train symmetric 80% Train+Valid Official FH-GNN refit using val-ES best_epoch."""
    import torch

    metric, task = metric_and_task(ds)
    is_clf = task == "classification"
    higher = metric != "mae"
    t0 = time.time()

    sp0 = load_split(ds, seeds[0])
    mol_graphs = {s: fh_loader.HiMolGraph(s) for s in sp0["drug"].astype(str).unique()}
    fast_items = {s: _to_fast_item(g) for s, g in mol_graphs.items()}
    del mol_graphs

    rows = []
    for seed in seeds:
        t_s = time.time()
        best_ep = ep_map[(ds, seed)]
        sp = load_split(ds, seed)
        for s in sp["drug"].astype(str).unique():
            if s not in fast_items:
                fast_items[s] = _to_fast_item(fh_loader.HiMolGraph(s))

        smiles_all = sp["drug"].astype(str).to_numpy()
        y_all = load_labels(ds, sp).astype(np.float64)
        tv_idx = np.flatnonzero((sp["split"] != "test").to_numpy())
        te_idx = np.flatnonzero((sp["split"] == "test").to_numpy())
        y_te = y_all[te_idx]

        torch.manual_seed(42 + seed)
        np.random.seed(42 + seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42 + seed)

        model = fh_model.FHGNN(
            "gric_22_tv", atom_fdim=89, bond_fdim=98, fp_fdim=6338, hidden_size=512, depth=7, device=dev, out_dim=1
        ).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        rng = np.random.default_rng(1000 + seed)
        y_gpu = torch.from_numpy(y_all.astype(np.float64)).to(dev)

        for _ep in range(1, best_ep + 1):
            model.train()
            for idx in _batch_chunks(tv_idx, batch_size=64, shuffle=True, rng=rng):
                b = _FastCachedBatchMolGraph([fast_items[smiles_all[i]] for i in idx], 6338)
                opt.zero_grad(set_to_none=True)
                lx = _fast_fhgnn_encode(fh_model, model.encoder, b)
                fx = model.mlp_fp(b.fp_x.to(dev))
                out = model.mlp(model.feature_fusion(torch.stack([lx, fx], dim=0))).reshape(-1)
                yb = y_gpu[torch.from_numpy(idx).to(dev)]
                if is_clf:
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(out.double(), yb)
                else:
                    loss = torch.mean((out.double() - yb) ** 2)
                loss.backward()
                opt.step()

        p_te = _predict_fhgnn(fh_model, model, smiles_all, fast_items, te_idx, is_clf, dev)
        p_tv = _predict_fhgnn(fh_model, model, smiles_all, fast_items, tv_idx, is_clf, dev)
        if is_clf:
            p_te = np.clip(p_te, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            p_tv = np.clip(p_tv, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
        sc_tv = float(score_metric(y_te, p_te, metric))

        p_gric = _fit_gric_is_addon(ds, sp, y_all, tv_idx, te_idx, p_tv, p_te, is_clf)
        sc_gric = float(score_metric(y_te, p_gric, metric))
        rows.append(
            {
                "dataset": ds,
                "task": task,
                "metric": metric,
                "seed": seed,
                "ckpt": "tv_refit",
                "best_epoch": best_ep,
                "fhgnn_tv_score": sc_tv,
                "fhgnn_tv_plus_gric_is": sc_gric,
                "addon_delta": (sc_gric - sc_tv) if higher else (sc_tv - sc_gric),
            }
        )
        del model, opt, y_gpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"    [FH-GNN TV] {ds:30s} seed={seed} ep={best_ep:3d} tv={sc_tv:.4f} +gric={sc_gric:.4f} ({time.time() - t_s:.1f}s)", flush=True)

    print(f"  [FH-GNN TV DONE] {ds:30s} in {time.time() - t0:.1f}s", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Official MLFGNN (with source-local compat adapter)
# ---------------------------------------------------------------------------


def _load_mlfgnn_source(vendor_dir: Path, name: str):
    p = vendor_dir / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"mlfgnn_vendor_{name}", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _mlfgnn_namespace(vendor_dir: Path, device: str, cache=None):
    import torch

    graph = _load_mlfgnn_source(vendor_dir, "graph")
    pubchem = _load_mlfgnn_source(vendor_dir, "PubChemFP")
    dyt = (vendor_dir / "dynamic_tanh.py").read_text()
    changed_dyt = dyt.replace("from timm.layers import LayerNorm2d\n", "").split("def convert_ln_to_dyt(module):")[0]
    changed_dyt = changed_dyt.replace('.to("cuda")', ".to(DEVICE)")
    d_mod = types.ModuleType("mlfgnn_dynamic_tanh")
    d_mod.DEVICE = device
    exec(compile(changed_dyt, str(vendor_dir / "dynamic_tanh.py"), "exec"), d_mod.__dict__)

    source = (vendor_dir / "model.py").read_text()
    changed = source
    for line in (
        "from graph import create_graph,GraphOne,GraphBatch\n",
        "from PubChemFP import GetPubChemFPs\n",
        "from dynamic_tanh import DynamicTanh\n",
    ):
        if changed.count(line) != 1:
            raise ValueError(f"Expected pinned MLFGNN import not found: {line!r}")
        changed = changed.replace(line, "")
    changed = changed.replace('.to("cuda")', ".to(DEVICE)").replace(".cuda()", ".to(DEVICE)")
    if '.cuda(' in changed or '.to("cuda")' in changed:
        raise ValueError("Unpatched CUDA transfer remained in MLFGNN source")
    if cache is not None:
        for fn in ("smiles_to_ecfps", "smiles_to_PubChem", "smiles_to_Pharmacophere"):
            original = f"{fn}(smile)"
            if changed.count(original) != 1:
                raise ValueError(f"Expected pinned MLFGNN FP call site not found: {original!r}")
            changed = changed.replace(original, f"cached_{fn}(smile)")

    m = types.ModuleType("mlfgnn_model")
    m.__dict__.update(
        DEVICE=device,
        DynamicTanh=d_mod.DynamicTanh,
        create_graph=graph.create_graph,
        GraphOne=graph.GraphOne,
        GraphBatch=graph.GraphBatch,
        GetPubChemFPs=pubchem.GetPubChemFPs,
    )
    if cache is not None:
        for fn, index in (("smiles_to_ecfps", 0), ("smiles_to_PubChem", 1), ("smiles_to_Pharmacophere", 2)):
            m.__dict__[f"cached_{fn}"] = lambda smile, k=index: torch.from_numpy(cache[smile][k].copy())
    exec(compile(changed, str(vendor_dir / "model.py"), "exec"), m.__dict__)
    return m, graph, pubchem


def _build_mlfgnn_model(vendor_dir: Path, config: dict | None = None, device: str = "cpu", cache=None):
    cfg = MLFGNN_DEFAULTS.copy() if config is None else dict(config)
    if set(cfg) != set(MLFGNN_DEFAULTS):
        raise ValueError("Exact MLFGNN constructor keys required")
    m, graph, pubchem = _mlfgnn_namespace(vendor_dir, device, cache)
    model = m.MultiMixedInformationNetwork(**cfg)
    if sum(p.numel() for p in model.parameters()) != 62600066:
        raise ValueError("Unexpected MLFGNN parameter count")
    return model, m, graph, pubchem


def _mlf_one_hot_unk(x, allow: list) -> list[int]:
    idx = allow.index(x) if x in allow else (len(allow) - 1)
    v = [0] * len(allow)
    v[idx] = 1
    return v


def _precompute_mlf_mol_data(smiles_list: list[str], get_pubchem_fps) -> dict[str, dict]:
    h_donor = Chem.MolFromSmarts("[$([N;!H0;v3,v4&+1]),$([O,S;H1;+0]),n&H1&+0]")
    h_acceptor = Chem.MolFromSmarts(
        "[$([O,S;H1;v2;!$(*-*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),$([N;v3;!$(N-*=[O,N,P,S])]),"
        "n&H0&+0,$([o,s;+0;!$([o,s]:n);!$([o,s]:c:n)])]"
    )
    acidic = Chem.MolFromSmarts("[$([C,S](=[O,S,P])-[O;H1,-1])]")
    basic = Chem.MolFromSmarts(
        "[#7;+,$([N;H2&+0][$([C,a]);!$([C,a](=O))]),$([N;H1&+0]([$([C,a]);!$([C,a](=O))])[$([C,a]);"
        "!$([C,a](=O))]),$([N;H0&+0]([C;!$(C(=O))])([C;!$(C(=O))])[C;!$(C(=O))])]"
    )
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    hyb_list = [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
        "other",
    ]

    cache: dict[str, dict] = {}
    for smi in smiles_list:
        s = str(smi)
        if s in cache:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Invalid RDKit mol for MLFGNN: {s!r}")

        hd = set(sum(mol.GetSubstructMatches(h_donor), ()))
        ha = set(sum(mol.GetSubstructMatches(h_acceptor), ()))
        ac = set(sum(mol.GetSubstructMatches(acidic), ()))
        ba = set(sum(mol.GetSubstructMatches(basic), ()))
        ring_info = mol.GetRingInfo()

        af = []
        n_atoms = mol.GetNumAtoms()
        for atom in mol.GetAtoms():
            aid = atom.GetIdx()
            v = (
                _mlf_one_hot_unk(atom.GetSymbol(), _SYM_LIST)
                + _mlf_one_hot_unk(atom.GetDegree(), [0, 1, 2, 3, 4, 5])
                + [atom.GetFormalCharge(), atom.GetNumRadicalElectrons()]
                + _mlf_one_hot_unk(atom.GetHybridization(), hyb_list)
                + [1 if atom.GetIsAromatic() else 0]
                + _mlf_one_hot_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
                + [
                    1 if atom.IsInRing() else 0,
                    1 if ring_info.IsAtomInRingOfSize(aid, 3) else 0,
                    1 if ring_info.IsAtomInRingOfSize(aid, 4) else 0,
                    1 if ring_info.IsAtomInRingOfSize(aid, 5) else 0,
                    1 if ring_info.IsAtomInRingOfSize(aid, 6) else 0,
                ]
                + _mlf_one_hot_unk(int(atom.GetChiralTag()), [0, 1, 2, 3])
                + [atom.GetMass() * 0.01]
                + _mlf_one_hot_unk(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5, 6])
                + [1 if aid in ha else 0, 1 if aid in hd else 0, 1 if aid in ac else 0, 1 if aid in ba else 0]
            )
            af.append(v)

        src_l, dst_l, bf_l = [], [], []
        for bond in mol.GetBonds():
            u, w = bond.GetBeginAtom().GetIdx(), bond.GetEndAtom().GetIdx()
            bt = bond.GetBondType()
            st = int(bond.GetStereo())
            fb = [
                0,
                1 if bt == Chem.rdchem.BondType.SINGLE else 0,
                1 if bt == Chem.rdchem.BondType.DOUBLE else 0,
                1 if bt == Chem.rdchem.BondType.TRIPLE else 0,
                1 if bt == Chem.rdchem.BondType.AROMATIC else 0,
                1 if bond.GetIsConjugated() else 0,
                1 if bond.IsInRing() else 0,
            ] + _mlf_one_hot_unk(st, list(range(6)))
            src_l.extend((u, w))
            dst_l.extend((w, u))
            bf_l.extend((fb, fb))

        fp_morgan = morgan_gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        fp_pubchem = np.asarray(get_pubchem_fps(Chem.AddHs(mol)), dtype=np.float32)
        fp_erg = np.asarray(AllChem.GetErGFingerprint(mol, fuzzIncrement=0.3, maxPath=21, minPath=1), dtype=np.float32)
        fp_all = np.concatenate([fp_morgan, fp_pubchem, fp_erg], axis=0)

        cache[s] = {
            "n_atoms": n_atoms,
            "atom_feat": np.asarray(af, dtype=np.float32),
            "edge_src": np.asarray(src_l, dtype=np.int64),
            "edge_dst": np.asarray(dst_l, dtype=np.int64),
            "bond_feat": np.asarray(bf_l, dtype=np.float32).reshape(-1, 13),
            "fp": fp_all,
        }
    return cache


def _load_or_build_mlf_precompute(ds: str, cache_dir: Path, get_pubchem_fps) -> dict[str, dict]:
    import torch

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"pre_{ds}.pt"
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)
    uniq = []
    seen = set()
    for seed in range(5):
        sp = load_split(ds, seed)
        for s in sp["drug"].astype(str).unique():
            if s not in seen:
                seen.add(s)
                uniq.append(s)
    pre = _precompute_mlf_mol_data(uniq, get_pubchem_fps)
    tmp_path = cache_dir / f"pre_{ds}.{os.getpid()}.tmp.pt"
    torch.save(pre, tmp_path)
    os.replace(tmp_path, cache_path)
    return pre


def _to_gpu_mol_items(pre: dict[str, dict], dev) -> dict[str, dict]:
    import torch

    gpu_cache = {}
    for s, d in pre.items():
        na = int(d["n_atoms"])
        e_src = torch.from_numpy(d["edge_src"]).to(dev)
        e_dst = torch.from_numpy(d["edge_dst"]).to(dev)
        deg = torch.zeros(na, dtype=torch.long, device=dev)
        if e_dst.numel() > 0:
            deg.index_add_(0, e_dst, torch.ones_like(e_dst))
        gpu_cache[s] = {
            "n_atoms": na,
            "atom_feat": torch.from_numpy(d["atom_feat"]).to(dev),
            "edge_src": e_src,
            "edge_dst": e_dst,
            "bond_feat": torch.from_numpy(d["bond_feat"]).to(dev),
            "fp": torch.from_numpy(d["fp"]).to(dev),
            "iso_mask": deg == 0,
        }
    return gpu_cache


def _assemble_batch_gpu(mol_items: list[dict], dev):
    import torch

    n_atoms_list = [d["n_atoms"] for d in mol_items]
    m_size = len(mol_items)
    max_na = max(n_atoms_list)

    na_t = torch.tensor(n_atoms_list, device=dev, dtype=torch.long)
    cum = torch.cumsum(na_t, dim=0) - na_t
    total_atoms = int((cum[-1] + na_t[-1]).item())

    x = torch.cat([d["atom_feat"] for d in mol_items], dim=0)
    fp = torch.stack([d["fp"] for d in mol_items], dim=0)
    iso_mask = torch.cat([d["iso_mask"] for d in mol_items], dim=0)

    mol_rng = torch.arange(m_size, device=dev, dtype=torch.long)
    node_mol = torch.repeat_interleave(mol_rng, na_t)
    flat_a = torch.arange(total_atoms, device=dev, dtype=torch.long) - torch.repeat_interleave(cum, na_t)

    pos_rng = torch.arange(max_na, device=dev, dtype=torch.long)
    pad_mask = torch.where(pos_rng.unsqueeze(0) < na_t.unsqueeze(1), 0.0, -1e9).view(m_size, 1, 1, max_na)

    adj_pad = torch.zeros((m_size, max_na, max_na), device=dev, dtype=torch.float32)
    adj_pad[node_mol, flat_a, flat_a] = 1.0

    e_counts = [int(d["edge_src"].numel()) for d in mol_items]
    if any(e_counts):
        e_cnt_t = torch.tensor(e_counts, device=dev, dtype=torch.long)
        e_off = torch.repeat_interleave(cum, e_cnt_t)
        e_mol = torch.repeat_interleave(mol_rng, e_cnt_t)
        e_src_local = torch.cat([d["edge_src"] for d in mol_items if d["edge_src"].numel() > 0])
        e_dst_local = torch.cat([d["edge_dst"] for d in mol_items if d["edge_dst"].numel() > 0])
        e_src = e_src_local + e_off
        e_dst = e_dst_local + e_off
        e_bf = torch.cat([d["bond_feat"] for d in mol_items if d["bond_feat"].numel() > 0], dim=0)
        adj_pad[e_mol, e_src_local, e_dst_local] = 1.0
    else:
        e_src = torch.empty(0, dtype=torch.long, device=dev)
        e_dst = torch.empty(0, dtype=torch.long, device=dev)
        e_bf = torch.empty((0, 13), dtype=torch.float32, device=dev)

    adj_norm_pad = (adj_pad / (adj_pad.sum(dim=-1, keepdim=True) + 1e-6)).unsqueeze(1)
    return x, fp, pad_mask, adj_norm_pad, e_src, e_dst, e_bf, node_mol, flat_a, iso_mask, m_size, max_na


def _segment_softmax(logits, seg_idx, num_segs: int):
    import torch

    if logits.numel() == 0:
        return logits
    l_f32 = logits.float()
    max_per = torch.full((num_segs, l_f32.size(1)), -1e9, device=l_f32.device, dtype=torch.float32)
    max_per.scatter_reduce_(0, seg_idx.unsqueeze(-1).expand_as(l_f32), l_f32, reduce="amax", include_self=True)
    exp_l = torch.exp(l_f32 - max_per[seg_idx])
    sum_exp = torch.zeros((num_segs, l_f32.size(1)), device=l_f32.device, dtype=torch.float32)
    sum_exp.index_add_(0, seg_idx, exp_l)
    return (exp_l / torch.clamp(sum_exp[seg_idx], min=1e-12)).to(logits.dtype)


def _fast_graph_transformer(gelu_tr, x, flat_m, flat_a, max_na: int, pad_mask, adj_norm_pad, m_size: int):
    import torch
    import torch.nn.functional as F

    gt = gelu_tr.GraphTransformer
    enc = gt.encoder
    h_cur = gt.src_embed(x)
    n_atoms = h_cur.size(0)
    for layer in enc.layers:
        attn = layer.self_attn
        h_norm = layer.sublayer[0].norm(h_cur)
        q_f, k_f, v_f = [lin(h_norm).view(n_atoms, attn.h, attn.d_k) for lin in attn.linears[:3]]
        q_pad = torch.zeros((m_size, max_na, attn.h, attn.d_k), device=h_cur.device, dtype=q_f.dtype)
        k_pad = torch.zeros((m_size, max_na, attn.h, attn.d_k), device=h_cur.device, dtype=k_f.dtype)
        v_pad = torch.zeros((m_size, max_na, attn.h, attn.d_k), device=h_cur.device, dtype=v_f.dtype)
        q_pad[flat_m, flat_a] = q_f
        k_pad[flat_m, flat_a] = k_f
        v_pad[flat_m, flat_a] = v_f

        q_p = q_pad.permute(0, 2, 1, 3)
        k_p = k_pad.permute(0, 2, 1, 3)
        v_p = v_pad.permute(0, 2, 1, 3)

        scores = torch.matmul(q_p, k_p.transpose(-2, -1)) / math.sqrt(attn.d_k)
        scores = scores + pad_mask.to(scores.dtype)
        p_attn = F.softmax(scores.float(), dim=-1).to(q_p.dtype)
        l_att = attn.lambdas[0].to(q_p.dtype) if attn.trainable_lambda else attn.lambdas[0]
        l_adj = attn.lambdas[1].to(q_p.dtype) if attn.trainable_lambda else attn.lambdas[1]
        p_w = attn.dropout(l_att * p_attn + l_adj * adj_norm_pad.to(q_p.dtype))
        out_p = torch.matmul(p_w, v_p).permute(0, 2, 1, 3)
        out_flat = out_p[flat_m, flat_a].reshape(n_atoms, attn.h * attn.d_k)
        h_cur = h_cur + layer.sublayer[0].dropout(attn.linears[-1](out_flat))

        ff_out = layer.feed_forward(layer.sublayer[1].norm(h_cur))
        h_cur = h_cur + layer.sublayer[1].dropout(ff_out)

    tr_features = enc.norm(h_cur)
    return gelu_tr.GeLU(gelu_tr.linear(tr_features)), tr_features


def _fast_mlfgnn_forward(
    model,
    x,
    fp,
    pad_mask,
    adj_norm_pad,
    e_src,
    e_dst,
    e_bf,
    node_mol,
    flat_a,
    iso_mask,
    m_size: int,
    max_na: int,
    is_clf: bool,
):
    import torch
    import torch.nn.functional as F

    n_atoms = x.size(0)
    fpn = model.FPN
    fpn_out = fpn.fc2(fpn.act_func(fpn.dropout(fpn.fc1(fp))))

    mal = model.MoleculeAttentionLayer
    mix = mal.AdaptiveMixtureLayer
    gat_block = mix.GeLUGAT
    g1 = gat_block.GATlayerV1

    new_af = F.leaky_relu(g1.atom_fc1(x), negative_slope=g1.leaky_alpha)
    nbr_t1 = g1.attend(g1.dropout_gnn(new_af))
    if e_src.numel() > 0:
        nbr_cat = torch.cat([x[e_src], e_bf], dim=-1)
        new_nbr = F.leaky_relu(g1.atom_fc2(nbr_cat), negative_slope=g1.leaky_alpha)
        fin_nbr = torch.cat([new_af[e_dst], new_nbr], dim=-1)
        attn_logits1 = F.leaky_relu(g1.W(g1.dropout_gnn(fin_nbr)), negative_slope=g1.leaky_alpha)
        score1 = _segment_softmax(attn_logits1, e_dst, n_atoms)
        t1 = torch.zeros((n_atoms, g1.out_features), device=x.device, dtype=x.dtype)
        t1.index_add_(0, e_dst, (score1 * nbr_t1[e_src]).to(x.dtype))
        ctx1 = F.elu(t1, alpha=g1.elu_alpha)
        if iso_mask.any():
            ctx1 = torch.where(iso_mask.unsqueeze(-1), new_af, ctx1)
    else:
        ctx1 = new_af
    gat_feat = g1.GRUcell(ctx1.float(), new_af.float()).to(x.dtype)
    g_0 = new_af

    all_tensors = [gat_feat]
    g2 = gat_block.GATlayerV2
    cur = gat_feat
    for _ in range(2, gat_block.number_layer + 1):
        nbr_t2 = g2.atom_fc2(g2.dropout_gnn(cur))
        if e_src.numel() > 0:
            fin_n2 = torch.cat([cur[e_dst], cur[e_src]], dim=-1)
            attn_l2 = F.leaky_relu(g2.atom_fc1(g2.dropout_gnn(fin_n2)), negative_slope=g2.leaky_alpha)
            score2 = _segment_softmax(attn_l2, e_dst, n_atoms)
            t2 = torch.zeros((n_atoms, g2.out_features), device=x.device, dtype=x.dtype)
            t2.index_add_(0, e_dst, (score2 * nbr_t2[e_src]).to(x.dtype))
            ctx2 = F.elu(t2, alpha=g2.elu_alpha)
            if iso_mask.any():
                ctx2 = torch.where(iso_mask.unsqueeze(-1), cur, ctx2)
        else:
            ctx2 = cur
        cur = g2.GRUcell(ctx2.float(), cur.float()).to(x.dtype)
        all_tensors.append(cur)

    all_stack = torch.stack(all_tensors, dim=0)
    gat_out = gat_block.GeLU(gat_block.linear(all_stack.mean(dim=0)))

    tr_out, _ = _fast_graph_transformer(mix.GeLUTransformer, x, node_mol, flat_a, max_na, pad_mask, adj_norm_pad, m_size)
    new_embedding = mix.ratio[0] * tr_out + mix.ratio[1] * gat_out

    mol_stack = torch.zeros((m_size, new_embedding.size(1)), device=x.device, dtype=x.dtype)
    mol_stack.index_add_(0, node_mol, new_embedding.to(x.dtype))

    gru_res = None
    for k in range(mal.molecule_layer_number + 1):
        if k == 0:
            three_cat = torch.cat([mol_stack[node_mol], g_0, tr_out], dim=-1)
            two_cat = torch.cat([g_0, tr_out], dim=-1)
        else:
            three_cat = torch.cat([mol_stack[node_mol], all_stack[k - 1][:m_size][node_mol], tr_out[:m_size][node_mol]], dim=-1)
            two_cat = torch.cat([all_stack[k - 1][:m_size][node_mol], tr_out[:m_size][node_mol]], dim=-1)

        mol_n2 = mal.leakyrelu(mal.molecule_linear1(mal.dropout(three_cat)))
        mol_sc = _segment_softmax(mol_n2, node_mol, m_size)
        mol_n3 = mal.molecule_linear2(mal.dropout(two_cat))
        mol_sum = torch.zeros((m_size, mol_n3.size(1)), device=x.device, dtype=x.dtype)
        mol_sum.index_add_(0, node_mol, (mol_sc * mol_n3).to(x.dtype))
        mol_ctx = F.elu(mol_sum, alpha=mal.elu_alpha)
        gru_in = mol_stack.float() if k == 0 else gru_res.float()
        gru_res = mal.GRUcell(mol_ctx.float(), gru_in).to(x.dtype)

    q_proj = model.to_query(fpn_out)
    k_proj = model.to_key(gru_res)
    v_proj = model.to_value(gru_res)
    attn_scores = torch.matmul(q_proj.float(), k_proj.float().transpose(-2, -1)) / (k_proj.size(-1) ** 0.5)
    attn_w = torch.softmax(attn_scores, dim=-1).to(v_proj.dtype)
    attn_out = torch.matmul(attn_w, v_proj)
    out = model.ffn(model.to_out(attn_out))
    if is_clf and not model.training:
        out = model.sigmoid(out.float())
    return out


def _verify_mlfgnn_equivalence(vendor_dir: Path, dev) -> None:
    import torch

    RDLogger.DisableLog("rdApp.*")
    sp = load_split("dili", 0)
    conn_smi = []
    for smi in sp["drug"].astype(str).unique():
        mol = Chem.MolFromSmiles(smi)
        if mol is not None and all(a.GetDegree() > 0 for a in mol.GetAtoms()):
            conn_smi.append(smi)
            if len(conn_smi) == 16:
                break

    dev_str = "cuda:0" if str(dev).startswith("cuda") else "cpu"
    _, _, pubchem = _mlfgnn_namespace(vendor_dir, dev_str, cache=None)
    pre = _precompute_mlf_mol_data(conn_smi, pubchem.GetPubChemFPs)
    m_tmp, graph_tmp, _ = _mlfgnn_namespace(vendor_dir, "cpu", cache=None)
    fps = {
        smi: tuple(fn(smi).numpy() for fn in (m_tmp.smiles_to_ecfps, m_tmp.smiles_to_PubChem, m_tmp.smiles_to_Pharmacophere))
        for smi in conn_smi
    }

    torch.manual_seed(123)
    ref_model, mod, graph, _ = _build_mlfgnn_model(vendor_dir, device=dev_str, cache=fps)
    ref_model.to(dev)
    ref_model.eval()
    gpu_pre = _to_gpu_mol_items(pre, dev)
    bx = _assemble_batch_gpu([gpu_pre[s] for s in conn_smi], dev)

    def _compat_batch():
        g = graph.create_graph(conn_smi)
        atoms, ids, bonds = g.get_feature()
        bonds = {k: v.to(dev) for k, v in bonds.items()}
        return ref_model(conn_smi, atoms.to(dev), mod.get_mask(g).to(dev), g.get_adjacency_matrix().to(dev), bonds, ids)[0]

    with torch.no_grad():
        out_ref = _compat_batch().reshape(-1)
        out_fast = _fast_mlfgnn_forward(ref_model, *bx, is_clf=True).reshape(-1)
        fwd_diff = float((out_ref - out_fast).abs().max().item())

    for mod_i in ref_model.modules():
        if isinstance(mod_i, torch.nn.Dropout):
            mod_i.p = 0.0
    ref_model.train()
    ref_model.zero_grad()
    _compat_batch().reshape(-1).sum().backward()
    grads_ref = [p.grad.detach().clone() for p in ref_model.parameters() if p.grad is not None]

    ref_model.zero_grad()
    _fast_mlfgnn_forward(ref_model, *bx, is_clf=True).reshape(-1).sum().backward()
    grads_fast = [p.grad.detach().clone() for p in ref_model.parameters() if p.grad is not None]
    grad_diff = max(float((a - b).abs().max().item()) for a, b in zip(grads_ref, grads_fast))

    print(f"[MLFGNN EQUIVALENCE GATE] FP32 fwd={fwd_diff:.3e} grad={grad_diff:.3e}", flush=True)
    if fwd_diff >= 1e-4 or grad_diff >= 1e-3:
        raise AssertionError(f"MLFGNN equivalence failed: fwd={fwd_diff}, grad={grad_diff}")
    del ref_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_mlfgnn_dataset(
    ds: str,
    seeds: list[int],
    vendor_dir: Path,
    cache_dir: Path,
    dev,
    use_bf16: bool = True,
) -> pd.DataFrame:
    """Train 50-epoch Official MLFGNN val-ES & ep50 on one dataset."""
    import torch
    import torch.nn.functional as F

    RDLogger.DisableLog("rdApp.*")
    _, _, pubchem = _mlfgnn_namespace(vendor_dir, "cpu", cache=None)
    metric, task = metric_and_task(ds)
    is_clf = task == "classification"
    higher = metric != "mae"
    t0 = time.time()

    pre = _load_or_build_mlf_precompute(ds, cache_dir, pubchem.GetPubChemFPs)
    gpu_pre = _to_gpu_mol_items(pre, dev)
    del pre

    rows = []
    for seed in seeds:
        t_s = time.time()
        sp = load_split(ds, seed)
        unseen = [s for s in sp["drug"].astype(str).unique() if s not in gpu_pre]
        if unseen:
            gpu_pre.update(_to_gpu_mol_items(_precompute_mlf_mol_data(unseen, pubchem.GetPubChemFPs), dev))

        smiles_all = sp["drug"].astype(str).to_numpy()
        mol_all = [gpu_pre[s] for s in smiles_all]
        y_all = load_labels(ds, sp).astype(np.float64)
        tr_idx = np.flatnonzero((sp["split"] == "train").to_numpy())
        va_idx = np.flatnonzero((sp["split"] == "valid").to_numpy())
        te_idx = np.flatnonzero((sp["split"] == "test").to_numpy())

        if is_clf:
            mu_y, sd_y = 0.0, 1.0
        else:
            mu_y = float(np.mean(y_all[tr_idx]))
            sd_y = float(np.std(y_all[tr_idx]))
            if sd_y < 1e-8:
                sd_y = 1.0
        y_scaled = (y_all - mu_y) / sd_y
        y_va, y_te = y_all[va_idx], y_all[te_idx]

        torch.manual_seed(42 + seed)
        np.random.seed(42 + seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42 + seed)

        cfg = dict(MLFGNN_DEFAULTS)
        cfg["dataset_type"] = "classification" if is_clf else "regression"
        model, _, _, _ = _build_mlfgnn_model(
            vendor_dir, config=cfg, device="cuda:0" if str(dev).startswith("cuda") else "cpu", cache=None
        )
        model.to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-3, fused=(dev.type == "cuda"))
        y_tr_gpu = torch.from_numpy(y_scaled.astype(np.float32)).to(dev)
        rng = np.random.default_rng(2000 + seed)

        best_val = -float("inf") if higher else float("inf")
        best_state = None
        best_ep = 50

        def eval_indices(idxs: np.ndarray) -> np.ndarray:
            model.eval()
            outs = []
            with torch.no_grad():
                for i in range(0, len(idxs), 128):
                    ch = idxs[i : i + 128]
                    bx = _assemble_batch_gpu([mol_all[j] for j in ch], dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and dev.type == "cuda"):
                        p = _fast_mlfgnn_forward(model, *bx, is_clf=is_clf).reshape(-1)
                    p_np = p.float().cpu().numpy().astype(np.float64)
                    if not is_clf:
                        p_np = p_np * sd_y + mu_y
                    outs.append(p_np)
            return np.concatenate(outs)

        for ep in range(1, 51):
            model.train()
            for ch in _batch_chunks(tr_idx, batch_size=64, shuffle=True, rng=rng):
                bx = _assemble_batch_gpu([mol_all[j] for j in ch], dev)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and dev.type == "cuda"):
                    out = _fast_mlfgnn_forward(model, *bx, is_clf=is_clf).reshape(-1)
                yb = y_tr_gpu[torch.from_numpy(ch).to(dev)]
                loss = F.binary_cross_entropy_with_logits(out.float(), yb) if is_clf else F.mse_loss(out.float(), yb)
                loss.backward()
                opt.step()

            if ep >= 10 and (ep % 5 == 0 or ep == 50):
                p_va = eval_indices(va_idx)
                if is_clf:
                    p_va = np.clip(p_va, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                vsc = float(score_metric(y_va, p_va, metric))
                improved = (vsc > best_val + 1e-6) if higher else (vsc < best_val - 1e-6)
                if improved or best_state is None:
                    best_val = vsc
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        p_te_50 = eval_indices(te_idx)
        p_tr_50 = eval_indices(tr_idx)
        if is_clf:
            p_te_50 = np.clip(p_te_50, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            p_tr_50 = np.clip(p_tr_50, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
        sc_50 = float(score_metric(y_te, p_te_50, metric))

        model.load_state_dict(best_state)
        p_te_ves = eval_indices(te_idx)
        p_tr_ves = eval_indices(tr_idx)
        if is_clf:
            p_te_ves = np.clip(p_te_ves, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            p_tr_ves = np.clip(p_tr_ves, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
        sc_ves = float(score_metric(y_te, p_te_ves, metric))

        for tag, ptr, pte, b_ep, sc_base in [
            ("val_es", p_tr_ves, p_te_ves, best_ep, sc_ves),
            ("ep50", p_tr_50, p_te_50, 50, sc_50),
        ]:
            p_gric = _fit_gric_is_addon(ds, sp, y_all, tr_idx, te_idx, ptr, pte, is_clf)
            sc_gric = float(score_metric(y_te, p_gric, metric))
            rows.append(
                {
                    "dataset": ds,
                    "task": task,
                    "metric": metric,
                    "seed": seed,
                    "ckpt": tag,
                    "best_epoch": b_ep,
                    "mlfgnn_score": sc_base,
                    "mlfgnn_plus_gric_is": sc_gric,
                    "addon_delta": (sc_gric - sc_base) if higher else (sc_base - sc_gric),
                }
            )

        del model, opt, y_tr_gpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"    [MLFGNN] {ds:30s} seed={seed} ves={sc_ves:.4f}(ep{best_ep}) ep50={sc_50:.4f} ({time.time() - t_s:.1f}s)", flush=True)

    print(f"  [MLFGNN DONE] {ds:30s} in {time.time() - t0:.1f}s", flush=True)
    return pd.DataFrame(rows)


def run_mlfgnn_tv_dataset(
    ds: str,
    seeds: list[int],
    ep_map: dict[tuple[str, int], int],
    vendor_dir: Path,
    cache_dir: Path,
    dev,
    use_bf16: bool = True,
) -> pd.DataFrame:
    """Train symmetric 80% Train+Valid Official MLFGNN refit using val-ES best_epoch."""
    import torch
    import torch.nn.functional as F

    RDLogger.DisableLog("rdApp.*")
    _, _, pubchem = _mlfgnn_namespace(vendor_dir, "cpu", cache=None)
    metric, task = metric_and_task(ds)
    is_clf = task == "classification"
    higher = metric != "mae"
    t0 = time.time()

    pre = _load_or_build_mlf_precompute(ds, cache_dir, pubchem.GetPubChemFPs)
    gpu_pre = _to_gpu_mol_items(pre, dev)
    del pre

    rows = []
    for seed in seeds:
        t_s = time.time()
        best_ep = ep_map[(ds, seed)]
        sp = load_split(ds, seed)
        unseen = [s for s in sp["drug"].astype(str).unique() if s not in gpu_pre]
        if unseen:
            gpu_pre.update(_to_gpu_mol_items(_precompute_mlf_mol_data(unseen, pubchem.GetPubChemFPs), dev))

        smiles_all = sp["drug"].astype(str).to_numpy()
        mol_all = [gpu_pre[s] for s in smiles_all]
        y_all = load_labels(ds, sp).astype(np.float64)
        tv_idx = np.flatnonzero((sp["split"] != "test").to_numpy())
        te_idx = np.flatnonzero((sp["split"] == "test").to_numpy())

        if is_clf:
            mu_y, sd_y = 0.0, 1.0
        else:
            mu_y = float(np.mean(y_all[tv_idx]))
            sd_y = float(np.std(y_all[tv_idx]))
            if sd_y < 1e-8:
                sd_y = 1.0
        y_scaled = (y_all - mu_y) / sd_y
        y_te = y_all[te_idx]

        torch.manual_seed(42 + seed)
        np.random.seed(42 + seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42 + seed)

        cfg = dict(MLFGNN_DEFAULTS)
        cfg["dataset_type"] = "classification" if is_clf else "regression"
        model, _, _, _ = _build_mlfgnn_model(
            vendor_dir, config=cfg, device="cuda:0" if str(dev).startswith("cuda") else "cpu", cache=None
        )
        model.to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-3, fused=(dev.type == "cuda"))
        y_tv_gpu = torch.from_numpy(y_scaled.astype(np.float32)).to(dev)
        rng = np.random.default_rng(2000 + seed)

        def eval_indices(idxs: np.ndarray) -> np.ndarray:
            model.eval()
            outs = []
            with torch.no_grad():
                for i in range(0, len(idxs), 128):
                    ch = idxs[i : i + 128]
                    bx = _assemble_batch_gpu([mol_all[j] for j in ch], dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and dev.type == "cuda"):
                        p = _fast_mlfgnn_forward(model, *bx, is_clf=is_clf).reshape(-1)
                    p_np = p.float().cpu().numpy().astype(np.float64)
                    if not is_clf:
                        p_np = p_np * sd_y + mu_y
                    outs.append(p_np)
            return np.concatenate(outs)

        for _ep in range(1, best_ep + 1):
            model.train()
            for ch in _batch_chunks(tv_idx, batch_size=64, shuffle=True, rng=rng):
                bx = _assemble_batch_gpu([mol_all[j] for j in ch], dev)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and dev.type == "cuda"):
                    out = _fast_mlfgnn_forward(model, *bx, is_clf=is_clf).reshape(-1)
                yb = y_tv_gpu[torch.from_numpy(ch).to(dev)]
                loss = F.binary_cross_entropy_with_logits(out.float(), yb) if is_clf else F.mse_loss(out.float(), yb)
                loss.backward()
                opt.step()

        p_te = eval_indices(te_idx)
        p_tv = eval_indices(tv_idx)
        if is_clf:
            p_te = np.clip(p_te, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            p_tv = np.clip(p_tv, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
        sc_tv = float(score_metric(y_te, p_te, metric))

        p_gric = _fit_gric_is_addon(ds, sp, y_all, tv_idx, te_idx, p_tv, p_te, is_clf)
        sc_gric = float(score_metric(y_te, p_gric, metric))
        rows.append(
            {
                "dataset": ds,
                "task": task,
                "metric": metric,
                "seed": seed,
                "ckpt": "tv_refit",
                "best_epoch": best_ep,
                "mlfgnn_tv_score": sc_tv,
                "mlfgnn_tv_plus_gric_is": sc_gric,
                "addon_delta": (sc_gric - sc_tv) if higher else (sc_tv - sc_gric),
            }
        )
        del model, opt, y_tv_gpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"    [MLFGNN TV] {ds:30s} seed={seed} ep={best_ep:2d} tv={sc_tv:.4f} +gric={sc_gric:.4f} ({time.time() - t_s:.1f}s)", flush=True)

    print(f"  [MLFGNN TV DONE] {ds:30s} in {time.time() - t0:.1f}s", flush=True)
    return pd.DataFrame(rows)


def _load_val_es_epochs(csv_path: Path) -> dict[tuple[str, int], int]:
    df = pd.read_csv(csv_path)
    ves = df[df["ckpt"] == "val_es"]
    return {(str(r["dataset"]), int(r["seed"])): int(r["best_epoch"]) for _, r in ves.iterrows()}


def parse_args() -> argparse.Namespace:
    """Parse CLI subcommands for Official FH-GNN and MLFGNN benchmarks."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fh = sub.add_parser("fhgnn", help="Run 100-epoch Official FH-GNN val-ES & ep100 across TDC datasets.")
    p_fh.add_argument("--upstream-fhgnn", type=Path, required=True, help="Path to cloned upstream FH-GNN repository.")
    p_fh.add_argument("--datasets", default="all")
    p_fh.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p_fh.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "official_fusion")
    p_fh.add_argument("--device", default="cuda:0")
    p_fh.add_argument("--verify-only", action="store_true")

    p_fhtv = sub.add_parser("fhgnn-tv-refit", help="Run symmetric 80%% Train+Valid refit for Official FH-GNN.")
    p_fhtv.add_argument("--upstream-fhgnn", type=Path, required=True, help="Path to cloned upstream FH-GNN repository.")
    p_fhtv.add_argument("--val-es-csv", type=Path, default=RESULTS_ROOT / "official_fusion" / "official_fhgnn_22_5seeds.csv")
    p_fhtv.add_argument("--datasets", default="all")
    p_fhtv.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p_fhtv.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "official_fusion")
    p_fhtv.add_argument("--device", default="cuda:0")

    p_mlf = sub.add_parser("mlfgnn", help="Run 50-epoch Official MLFGNN val-ES & ep50 across TDC datasets.")
    p_mlf.add_argument("--upstream-mlfgnn", type=Path, required=True, help="Path to cloned upstream MLFGNN repository.")
    p_mlf.add_argument("--datasets", default="all")
    p_mlf.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p_mlf.add_argument("--cache-dir", type=Path, default=CACHE_ROOT / "official_mlfgnn")
    p_mlf.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "official_fusion")
    p_mlf.add_argument("--device", default="cuda:0")
    p_mlf.add_argument("--no-bf16", action="store_true")
    p_mlf.add_argument("--verify-only", action="store_true")

    p_mlftv = sub.add_parser("mlfgnn-tv-refit", help="Run symmetric 80%% Train+Valid refit for Official MLFGNN.")
    p_mlftv.add_argument("--upstream-mlfgnn", type=Path, required=True, help="Path to cloned upstream MLFGNN repository.")
    p_mlftv.add_argument("--val-es-csv", type=Path, default=RESULTS_ROOT / "official_fusion" / "official_mlfgnn_22_5seeds.csv")
    p_mlftv.add_argument("--datasets", default="all")
    p_mlftv.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p_mlftv.add_argument("--cache-dir", type=Path, default=CACHE_ROOT / "official_mlfgnn")
    p_mlftv.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "official_fusion")
    p_mlftv.add_argument("--device", default="cuda:0")
    p_mlftv.add_argument("--no-bf16", action="store_true")

    return parser.parse_args()


def main() -> int:
    """Dispatch Official FH-GNN and MLFGNN subcommands."""
    args = parse_args()
    import torch

    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    if args.command == "fhgnn":
        fh_feat, fh_loader, fh_model = _load_upstream_fhgnn(args.upstream_fhgnn)
        _apply_minimal_fh_patches(fh_feat, fh_loader)
        if args.verify_only:
            _verify_fhgnn_equivalence(fh_feat, fh_loader, fh_model, dev)
            return 0
        args.output_dir.mkdir(parents=True, exist_ok=True)
        frames = [run_fhgnn_dataset(ds, args.seeds, fh_feat, fh_loader, fh_model, dev) for ds in parse_datasets(args.datasets)]
        out = pd.concat(frames, ignore_index=True)
        out_csv = args.output_dir / "official_fhgnn_22_5seeds.csv"
        out.to_csv(out_csv, index=False)
        print(f"Saved {len(out)} rows -> {out_csv}", flush=True)
        return 0

    if args.command == "fhgnn-tv-refit":
        fh_feat, fh_loader, fh_model = _load_upstream_fhgnn(args.upstream_fhgnn)
        _apply_minimal_fh_patches(fh_feat, fh_loader)
        ep_map = _load_val_es_epochs(args.val_es_csv)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        frames = [run_fhgnn_tv_dataset(ds, args.seeds, ep_map, fh_loader, fh_model, dev) for ds in parse_datasets(args.datasets)]
        out = pd.concat(frames, ignore_index=True)
        out_csv = args.output_dir / "official_fhgnn_22_5seeds_tv_refit.csv"
        out.to_csv(out_csv, index=False)
        print(f"Saved {len(out)} rows -> {out_csv}", flush=True)
        return 0

    if args.command == "mlfgnn":
        vendor_dir = Path(args.upstream_mlfgnn).resolve()
        if not vendor_dir.is_dir():
            raise FileNotFoundError(f"Upstream MLFGNN directory not found: {vendor_dir}")
        if args.verify_only:
            _verify_mlfgnn_equivalence(vendor_dir, dev)
            return 0
        args.output_dir.mkdir(parents=True, exist_ok=True)
        frames = [
            run_mlfgnn_dataset(ds, args.seeds, vendor_dir, args.cache_dir, dev, use_bf16=not args.no_bf16)
            for ds in parse_datasets(args.datasets)
        ]
        out = pd.concat(frames, ignore_index=True)
        out_csv = args.output_dir / "official_mlfgnn_22_5seeds.csv"
        out.to_csv(out_csv, index=False)
        print(f"Saved {len(out)} rows -> {out_csv}", flush=True)
        return 0

    if args.command == "mlfgnn-tv-refit":
        vendor_dir = Path(args.upstream_mlfgnn).resolve()
        if not vendor_dir.is_dir():
            raise FileNotFoundError(f"Upstream MLFGNN directory not found: {vendor_dir}")
        ep_map = _load_val_es_epochs(args.val_es_csv)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        frames = [
            run_mlfgnn_tv_dataset(ds, args.seeds, ep_map, vendor_dir, args.cache_dir, dev, use_bf16=not args.no_bf16)
            for ds in parse_datasets(args.datasets)
        ]
        out = pd.concat(frames, ignore_index=True)
        out_csv = args.output_dir / "official_mlfgnn_22_5seeds_tv_refit.csv"
        out.to_csv(out_csv, index=False)
        print(f"Saved {len(out)} rows -> {out_csv}", flush=True)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
