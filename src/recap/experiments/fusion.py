"""Published GNN+manual-feature fusion baselines (the main-table lineage).

Controlled mode: each fusion operator is reimplemented on top of the same fixed GCN
embedding cache + manual block every other combiner uses, with the backbone held fixed, to
isolate the fusion mechanism on an identical backbone. The co-trained, full-strength versions
of these methods live in cotrain.py. Per-method reconstruction notes are in BASELINES.md.

Operators (all on the fixed GCN embedding + manual block):
  fh_gnn          FH-GNN adaptive/additive graph-feature fusion  P = mlp(W_F*fx + W_G*hG + b)
                  (Fingerprint-enhanced hierarchical GNN, J. Pharm. Anal. 2025, PMC12246612)
  add_gnn         Add-GNN operator-level reconstruction: additive attention over
                  [graph, manual] tokens. The paper's full Add-GNN layer applies additive
                  attention inside message passing over neighboring node and edge features.
  mlfgnn          MLFGNN reconstruction interaction/cross attention (multi-head attention over the two
                  modality tokens) (J. Chem. Inf. Model. 2025); the Graph Transformer branch
                  from the published model is omitted in this reconstruction.
  krovex          KROVEX Kronecker outer product: PCA(h) (x) screened descriptors -> BN-MLP
  gated_ensemble  (tier 2) prediction-level gate: gate*gnn + (1-gate)*manual, learned gate
"""

from __future__ import annotations

import time

import numpy as np
import torch
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNetCV
from torch import nn

from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task
from recap.eval.metrics import aligned, score_all, score_metric
from recap.features.blocks import BLOCKS as ALL_BLOCKS
from recap.preprocess.manual import preprocess_encoder, preprocess_manual

PRIMARY_BLOCKS = tuple(ALL_BLOCKS.keys())
CLIP = 1e-6
KROVEX_NSIS = 30  # SIS screen size (KROVEX nsis)
KROVEX_EMB_K = 20  # PCA graph-embedding dim for the Kronecker product (KROVEX)

TIER = {"fh_gnn": "main", "add_gnn": "main", "mlfgnn": "main", "krovex": "main", "gated_ensemble": "tier2"}
IMPLEMENTED = tuple(TIER)
# add_gnn / mlfgnn are operator-level reconstructions (reconstruction notes in BASELINES.md).
APPROXIMATE = ("add_gnn", "mlfgnn")


def _set_determinism(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _train_head(model, x_tr, y_tr, x_va, y_va, task, metric, device, epochs=300, lr=1e-3, wd=1e-4):
    """Train a torch head, keeping the epoch with the best VALIDATION metric (the
    symmetric-tuning budget granted to every baseline). Returns (best-epoch model, n_epochs)."""
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss() if task == "classification" else nn.MSELoss()
    xt = [t.to(device) for t in x_tr]
    yt = torch.tensor(y_tr, dtype=torch.float32, device=device)
    best_state, best_obj, best_epoch = None, -np.inf, 0
    for e in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(*xt).squeeze(-1)
        loss_fn(out, yt).backward()
        opt.step()
        obj = aligned(score_metric(y_va, _infer(model, x_va, device, task), metric), metric)
        if obj > best_obj:
            best_obj, best_epoch = obj, e
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch + 1


def _fit_fixed(model, x_tr, y_tr, n_epochs, task, device, lr=1e-3, wd=1e-4):
    """Refit a fresh head for a FIXED epoch count (no selection) — the train+valid refit
    stage, using the epoch count selected on validation in the train-only stage."""
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss() if task == "classification" else nn.MSELoss()
    xt = [t.to(device) for t in x_tr]
    yt = torch.tensor(y_tr, dtype=torch.float32, device=device)
    model.train()
    for _ in range(max(1, n_epochs)):
        opt.zero_grad(set_to_none=True)
        loss_fn(model(*xt).squeeze(-1), yt).backward()
        opt.step()
    return model


@torch.no_grad()
def _infer(model, x, device, task) -> np.ndarray:
    model.eval()
    out = model(*[t.to(device) for t in x]).squeeze(-1).cpu().numpy()
    return expit(out) if task == "classification" else out


def _standardize_reg(y, tr, task):
    """For regression, train the head on standardized y for stability; identity for clf."""
    if task == "classification":
        return y.astype(np.float32), (0.0, 1.0)
    mu, sd = float(y[tr].mean()), float(y[tr].std() + 1e-8)
    return ((y - mu) / sd).astype(np.float32), (mu, sd)


# --- operators --------------------------------------------------------------
class FHGnnHead(nn.Module):
    """FH-GNN adaptive/additive fusion: fx = tau(W_b*F + b_b); P = mlp(W_F*fx + W_G*hG + b).

    In controlled mode hG is the fixed GCN pooled embedding (the paper uses a D-MPNN
    hierarchical graph) and F is the manual block (the paper uses a 5-fingerprint set)."""

    def __init__(self, emb_dim, man_dim, hidden=128, fuse=128):
        super().__init__()
        self.fp_enc = nn.Sequential(nn.Linear(man_dim, hidden), nn.ReLU())  # fx = τ(W_β F + b)
        self.w_f = nn.Linear(hidden, fuse)  # W_F · fx
        self.w_g = nn.Linear(emb_dim, fuse)  # W_G · hG
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(fuse, fuse), nn.ReLU(), nn.Linear(fuse, 1))

    def forward(self, h, m):
        fx = self.fp_enc(m)
        return self.head(self.w_f(fx) + self.w_g(h))


class AddGnnHead(nn.Module):
    """Add-GNN operator-level additive attention over the graph and manual tokens.

    The published Add-GNN layer applies additive attention during message passing over
    neighboring node and edge features, then combines the graph representation with RDKit
    descriptors. This head only reconstructs the modality-fusion operator:
    score_i = v^T tanh(t_i) over two projected modality tokens, softmax-weighted sum, MLP head."""

    def __init__(self, emb_dim, man_dim, d=128):
        super().__init__()
        self.g_proj = nn.Linear(emb_dim, d)
        self.m_proj = nn.Sequential(nn.Linear(man_dim, d), nn.ReLU())
        self.att = nn.Linear(d, 1)  # v in vᵀ tanh(t)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, h, m):
        tg, tm = self.g_proj(h), self.m_proj(m)
        scores = torch.cat([self.att(torch.tanh(tg)), self.att(torch.tanh(tm))], dim=1)  # (N,2)
        a = torch.softmax(scores, dim=1)
        fused = a[:, :1] * tg + a[:, 1:] * tm
        return self.head(fused)


class MlfgnnHead(nn.Module):
    """MLFGNN reconstruction interaction/cross attention fusion of graph and fingerprint tokens.

    The paper's intra-graph GAT + Graph Transformer encoder is not reconstructed here: the
    fixed backbone supplies the graph token, and the graph-fingerprint interaction is kept as
    multi-head attention over the two modality tokens."""

    def __init__(self, emb_dim, man_dim, d=128, heads=4):
        super().__init__()
        self.g_proj = nn.Linear(emb_dim, d)
        self.m_proj = nn.Sequential(nn.Linear(man_dim, d), nn.ReLU())
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, h, m):
        tokens = torch.stack([self.g_proj(h), self.m_proj(m)], dim=1)  # (N, 2, d)
        out, _ = self.attn(tokens, tokens, tokens)
        return self.head(out.mean(dim=1))


class KronHead(nn.Module):
    """BN-MLP head over the (standardized) Kronecker product features (KROVEX)."""

    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


class GateNet(nn.Module):
    """Per-instance mixing gate from [h ; gnn_pred ; manual_pred] (tier-2 gated ensemble)."""

    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x)


def _select_descriptors(manual, y, tr):
    """SIS screen (top-NSIS by |corr|) then ElasticNet keep-nonzero (single-pass approximation
    of the original iterative screening)."""
    mt, yt = manual[tr], y[tr].astype(float)
    cor = np.array([abs(np.corrcoef(mt[:, j], yt)[0, 1]) if mt[:, j].std() > 0 else 0.0
                    for j in range(mt.shape[1])])
    top = np.argsort(np.nan_to_num(cor))[::-1][:KROVEX_NSIS]
    try:
        en = ElasticNetCV(l1_ratio=0.5, cv=3, n_alphas=20, max_iter=2000).fit(mt[:, top], yt)
        keep = top[np.abs(en.coef_) > 1e-8]
        return keep if len(keep) else top[:10]
    except Exception:  # noqa: BLE001
        return top[:10]


def _predict_two_modality(make_model, h_pre, manual, gnn, labels, tr, va, te, task, metric, seed, device):
    """Train a [graph-emb, manual] fusion head (val-best epoch) and predict all rows.
    Shared by fh_gnn / add_gnn / mlfgnn (only the head module differs)."""
    _set_determinism(seed)
    y_s, (mu, sd) = _standardize_reg(labels, tr, task)
    model = make_model(h_pre.shape[1], manual.shape[1])
    ht, mt = torch.tensor(h_pre, dtype=torch.float32), torch.tensor(manual, dtype=torch.float32)
    model, _ep = _train_head(model, (ht[tr], mt[tr]), y_s[tr], (ht[va], mt[va]), labels[va], task, metric, device)
    pred = _infer(model, (ht, mt), device, task)
    pred = pred if task == "classification" else pred * sd + mu
    return np.clip(pred, CLIP, 1 - CLIP) if task == "classification" else pred


def _predict_fh_gnn(*a):
    return _predict_two_modality(FHGnnHead, *a)


def _predict_add_gnn(*a):
    return _predict_two_modality(AddGnnHead, *a)


def _predict_mlfgnn(*a):
    return _predict_two_modality(MlfgnnHead, *a)


def _build_kron(h_pre, manual, labels, fit_mask):
    """Standardized Kronecker product PCA(h)⊗SIS-selected-desc; PCA/selection/scaling fit
    on fit_mask only."""
    pca = PCA(n_components=min(KROVEX_EMB_K, h_pre.shape[1])).fit(h_pre[fit_mask])
    he = pca.transform(h_pre)
    desc = manual[:, _select_descriptors(manual, labels, fit_mask)]
    kron = (he[:, :, None] * desc[:, None, :]).reshape(he.shape[0], -1)
    kmu, ksd = kron[fit_mask].mean(0), kron[fit_mask].std(0) + 1e-8
    return ((kron - kmu) / ksd).astype(np.float32)


def _predict_krovex(h_pre, manual, gnn, labels, tr, va, te, task, metric, seed, device):
    _set_determinism(seed)
    kron = _build_kron(h_pre, manual, labels, tr)
    y_s, (mu, sd) = _standardize_reg(labels, tr, task)
    kt = torch.tensor(kron, dtype=torch.float32)
    model, _ep = _train_head(KronHead(kron.shape[1]), (kt[tr],), y_s[tr], (kt[va],), labels[va], task, metric, device)
    pred = _infer(model, (kt,), device, task)
    pred = pred if task == "classification" else pred * sd + mu
    return np.clip(pred, CLIP, 1 - CLIP) if task == "classification" else pred


def _predict_gated_ensemble(h_pre, manual, gnn, labels, tr, va, te, task, metric, seed, device):
    """gate = σ(GateNet([h; gnn_oof/final; manual_pred])); out = gate·gnn + (1−gate)·manual.
    Trained on OOF gnn/manual predictions, applied with final/full predictions (no leakage)."""
    from recap.baselines.readouts import oof_and_full_label

    _set_determinism(seed)
    gnn_oof, gnn_final = gnn  # (oof_pred, final_pred); OOF defined on TRAIN rows only
    m_oof, m_full = oof_and_full_label(manual, labels, tr, task, seed, alpha=1000.0, C=0.01)
    # Train the gate on OOF predictions (honest); evaluate/apply with final predictions
    # everywhere off-train (OOF is NaN off-train). Both feature views share the train scaler.
    feat_oof = np.concatenate([h_pre, gnn_oof[:, None], m_oof[:, None]], axis=1).astype(np.float32)
    feat_full = np.concatenate([h_pre, gnn_final[:, None], m_full[:, None]], axis=1).astype(np.float32)
    fmu, fsd = feat_oof[tr].mean(0), feat_oof[tr].std(0) + 1e-8
    feat_oof = (feat_oof - fmu) / fsd
    feat_full = (feat_full - fmu) / fsd

    model = GateNet(feat_oof.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    xt = torch.tensor(feat_oof[tr], dtype=torch.float32, device=device)
    g_tr = torch.tensor(gnn_oof[tr], dtype=torch.float32, device=device)
    mtr = torch.tensor(m_oof[tr], dtype=torch.float32, device=device)
    ytr = torch.tensor(labels[tr], dtype=torch.float32, device=device)
    x_va = torch.tensor(feat_full[va], dtype=torch.float32, device=device)
    best_state, best_obj = None, -np.inf
    for _ in range(300):
        model.train()
        opt.zero_grad(set_to_none=True)
        gate = torch.sigmoid(model(xt).squeeze(-1))
        pred = gate * g_tr + (1 - gate) * mtr
        pred = torch.clamp(pred, CLIP, 1 - CLIP) if task == "classification" else pred
        loss_fn(pred, ytr).backward()
        opt.step()
        with torch.no_grad():
            gate_va = torch.sigmoid(model(x_va).squeeze(-1)).cpu().numpy()
        pred_va = gate_va * gnn_final[va] + (1 - gate_va) * m_full[va]
        obj = aligned(score_metric(labels[va], pred_va, metric), metric)
        if obj > best_obj:
            best_obj, best_state = obj, {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        gate_full = torch.sigmoid(model(torch.tensor(feat_full, dtype=torch.float32, device=device)).squeeze(-1)).cpu().numpy()
    pred = gate_full * gnn_final + (1 - gate_full) * m_full
    return np.clip(pred, CLIP, 1 - CLIP) if task == "classification" else pred


OPERATORS = {
    "fh_gnn": _predict_fh_gnn,
    "add_gnn": _predict_add_gnn,
    "mlfgnn": _predict_mlfgnn,
    "krovex": _predict_krovex,
    "gated_ensemble": _predict_gated_ensemble,
}


# --- train+valid refit variants (select epoch on train-only+valid, refit on train+valid) --
def _two_modality_tv(make_model, h_s, m_s, h_t, m_t, gnn_s, gnn_t, labels, tr, va, trval, te, task, metric, seed, device):
    _set_determinism(seed)
    ys_s, _ = _standardize_reg(labels, tr, task)
    hs, ms = torch.tensor(h_s, dtype=torch.float32), torch.tensor(m_s, dtype=torch.float32)
    _m, ep = _train_head(make_model(h_s.shape[1], m_s.shape[1]), (hs[tr], ms[tr]), ys_s[tr],
                         (hs[va], ms[va]), labels[va], task, metric, device)
    _set_determinism(seed)  # reproducible refit init
    ys_t, (mu, sd) = _standardize_reg(labels, trval, task)
    ht, mt = torch.tensor(h_t, dtype=torch.float32), torch.tensor(m_t, dtype=torch.float32)
    model = _fit_fixed(make_model(h_t.shape[1], m_t.shape[1]), (ht[trval], mt[trval]), ys_t[trval], ep, task, device)
    pred = _infer(model, (ht, mt), device, task)
    pred = pred if task == "classification" else pred * sd + mu
    return np.clip(pred, CLIP, 1 - CLIP) if task == "classification" else pred


def _krovex_tv(h_s, m_s, h_t, m_t, gnn_s, gnn_t, labels, tr, va, trval, te, task, metric, seed, device):
    _set_determinism(seed)
    ks = _build_kron(h_s, m_s, labels, tr)
    ys_s, _ = _standardize_reg(labels, tr, task)
    kst = torch.tensor(ks, dtype=torch.float32)
    _m, ep = _train_head(KronHead(ks.shape[1]), (kst[tr],), ys_s[tr], (kst[va],), labels[va], task, metric, device)
    _set_determinism(seed)
    kt = _build_kron(h_t, m_t, labels, trval)
    ys_t, (mu, sd) = _standardize_reg(labels, trval, task)
    ktt = torch.tensor(kt, dtype=torch.float32)
    model = _fit_fixed(KronHead(kt.shape[1]), (ktt[trval],), ys_t[trval], ep, task, device)
    pred = _infer(model, (ktt,), device, task)
    pred = pred if task == "classification" else pred * sd + mu
    return np.clip(pred, CLIP, 1 - CLIP) if task == "classification" else pred


FUSION_TV = {
    "fh_gnn": lambda *a: _two_modality_tv(FHGnnHead, *a),
    "add_gnn": lambda *a: _two_modality_tv(AddGnnHead, *a),
    "mlfgnn": lambda *a: _two_modality_tv(MlfgnnHead, *a),
    "krovex": _krovex_tv,
}


def run_fusion_trainval_one(dataset, seed, sel_cache="gcn", tv_cache="gcn_tv",
                            blocks=("all",), methods=tuple(FUSION_TV), device="cpu") -> list[dict]:
    """Main-table fusion baselines under the train+valid protocol (select epoch on the
    train-only cache + valid, refit on train+valid). Same schema as trainval.py."""
    split = load_split(dataset, seed)
    labels = load_labels(dataset, split)
    metric, task = metric_and_task(dataset)
    tr = split["split"].to_numpy() == "train"
    va = split["split"].to_numpy() == "valid"
    te = split["split"].to_numpy() == "test"
    trval = tr | va
    h_s, oof_s, fin_s = load_gnn_cache(sel_cache, dataset, seed, split)
    h_t, oof_t, fin_t = load_gnn_cache(tv_cache, dataset, seed, split)
    if task == "classification":
        oof_s, fin_s = np.clip(oof_s, CLIP, 1 - CLIP), np.clip(fin_s, CLIP, 1 - CLIP)
        oof_t, fin_t = np.clip(oof_t, CLIP, 1 - CLIP), np.clip(fin_t, CLIP, 1 - CLIP)
    hp_s, hp_t = preprocess_encoder(h_s, tr), preprocess_encoder(h_t, trval)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

    rows: list[dict] = []
    for block in blocks:
        raw = load_features(block, dataset, split)[0]
        m_s, m_t = preprocess_manual(raw, tr), preprocess_manual(raw, trval)
        for name in methods:
            t = time.perf_counter()
            pred = FUSION_TV[name](hp_s, m_s, hp_t, m_t, (oof_s, fin_s), (oof_t, fin_t),
                                   labels, tr, va, trval, te, task, metric, seed, dev)
            fit_seconds = float(time.perf_counter() - t)
            rows.append({
                "dataset": dataset, "seed": seed, "block": block, "variant": name, "tier": TIER[name],
                "protocol": "trainval", "split": "test", "metric": metric, "task": task,
                "value": float(score_metric(labels[te], pred[te], metric)),
                "fit_seconds": fit_seconds, **score_all(labels[te], pred[te], task),
            })
    return rows


def run_fusion_one(dataset, seed, cache_version="gcn", blocks=PRIMARY_BLOCKS,
                   methods=IMPLEMENTED, mode="controlled", device="cpu") -> list[dict]:
    if mode != "controlled":
        raise NotImplementedError(
            f"fusion mode={mode!r} not available here; this module covers the frozen-backbone "
            "(controlled) operators. The co-trained, full-strength versions are in cotrain.py."
        )
    unknown = [m for m in methods if m not in OPERATORS]
    if unknown:
        raise ValueError(f"unknown/pending fusion methods {unknown}; implemented: {IMPLEMENTED}")

    split = load_split(dataset, seed)
    labels = load_labels(dataset, split)
    metric, task = metric_and_task(dataset)
    tr = split["split"].to_numpy() == "train"
    va = split["split"].to_numpy() == "valid"
    te = split["split"].to_numpy() == "test"
    h, gnn_oof, gnn_final = load_gnn_cache(cache_version, dataset, seed, split)
    if task == "classification":
        gnn_oof = np.clip(gnn_oof, CLIP, 1.0 - CLIP)
        gnn_final = np.clip(gnn_final, CLIP, 1.0 - CLIP)
    h_pre = preprocess_encoder(h, tr)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

    rows: list[dict] = []
    for block in blocks:
        manual = preprocess_manual(load_features(block, dataset, split)[0], tr)
        for name in methods:
            t = time.perf_counter()
            pred = OPERATORS[name](h_pre, manual, (gnn_oof, gnn_final), labels, tr, va, te, task, metric, seed, dev)
            fit_seconds = float(time.perf_counter() - t)
            for split_name, mask in (("valid", va), ("test", te)):
                rows.append({
                    "dataset": dataset, "seed": seed, "block": block, "variant": name,
                    "tier": TIER[name], "split": split_name, "metric": metric, "task": task,
                    "mode": mode, "value": float(score_metric(labels[mask], pred[mask], metric)),
                    "fit_seconds": fit_seconds, **score_all(labels[mask], pred[mask], task),
                })
    return rows
