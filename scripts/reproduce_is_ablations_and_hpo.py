#!/usr/bin/env python3
"""Reproduce Dual-GCN IS ablations, multi-regime HPO benchmarks, CatBoost audit, and Proposition 1-2 verification.

Manuscript coverage:
    - Main Table 2 & Figure 3d & Supplementary Table S27: Multi-cohort linear, KRR,
      and LightGBM fixed-vs-tuned validation-selection benchmark (n_val in {16..full})
      and four-term regret decomposition on 20-epoch GCN, D-MPNN-50, and optional
      Biogen ChemBERTa-77M.
    - Main Table 6, Figure 5a-c & Supplementary Tables S4, S7-S12: Dual-GCN 7-axis
      100% in-sample design-choice ablations across 22 TDC endpoints x 5 seeds,
      symmetric leave-one-dataset-out (LODO) penalty selection, and Canonical GCN
      nonlinear validation-regime audits.
    - Supplementary Table S15: CatBoost Default vs MapLight preset vs 18-config HPO
      under full validation and n_val=16 sub-draws.
    - Main Figure 4b & Supplementary Table S5: Float64 Proposition 1-2 algebraic
      identity verification across up to 360 splits (maximum identity error <= 1e-10)
      and 5,000-resample endpoint bootstrap 95% CIs for alpha*.

Subcommands:
    is-ablations       Run Dual-GCN 7-axis 100% IS ablations across TDC endpoints.
    val-regimes        Run multi-regime linear/KRR/LightGBM fixed-vs-tuned benchmark.
    catboost-hpo       Run CatBoost Default vs MapLight vs 18-config HPO audit.
    expost-identities  Verify Proposition 1-2 FWL identities and endpoint alpha* CIs.

Example:
    python scripts/reproduce_is_ablations_and_hpo.py is-ablations --datasets all --device cuda:0
    python scripts/reproduce_is_ablations_and_hpo.py val-regimes --datasets all --gpus 0
    python scripts/reproduce_is_ablations_and_hpo.py catboost-hpo
    python scripts/reproduce_is_ablations_and_hpo.py expost-identities
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import sys
import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from gric import DEFAULT_RIDGE_ALPHA, PROBABILITY_CLIP_EPS
from recap.baselines.readouts import stacking_input
from recap.data.datasets import parse_datasets
from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task
from recap.eval.calibration import brier_score, ece, nll
from recap.eval.metrics import aligned, score_metric
from recap.paths import CACHE_ROOT, RESULTS_ROOT
from recap.preprocess.manual import preprocess_encoder
from reproduce_tab3_matched_and_penalties import load_aligned_gcn_cache, resolve_cache_path

if TYPE_CHECKING:
    import torch

# Penalty & hyperparameter grids
PENALTY_GRID_8: tuple[float, ...] = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0)
ALPHAS_16: np.ndarray = np.sort(np.unique(np.concatenate([np.logspace(2.0, 5.5, 15), np.array([30.0, 3000.0])])))
ALPHAS_15: np.ndarray = np.sort(np.unique(np.append(np.logspace(2.0, 5.5, 15), 3000.0)))
IDX_3000_16: int = int(np.argmin(np.abs(ALPHAS_16 - 3000.0)))
IDX_3000_15: int = int(np.argmin(np.abs(ALPHAS_15 - 3000.0)))
IDX_3000_8: int = PENALTY_GRID_8.index(3000.0)

GAMMA_GRID: np.ndarray = np.linspace(0.0, 1.0, 21)
IDX_G05: int = 10
IDX_G10: int = 20

KRR_GAMMA_MULTS: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
KRR_ALPHAS: tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
IDX_KRR_DEF: int = KRR_GAMMA_MULTS.index(1.0) * len(KRR_ALPHAS) + KRR_ALPHAS.index(1.0)

LGBM_BASE_CONFIGS: list[tuple[float, int, int]] = [
    (lr, leaves, mcs) for lr in (0.03, 0.1) for leaves in (7, 31) for mcs in (10, 30)
]
LGBM_TREES: tuple[int, ...] = (25, 100, 200)
IDX_LGBM_GRID_DEF: int = 6 * 3 + 1

PLS_COMPONENTS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
LASSO_ALPHAS: tuple[float, ...] = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
ENET_ALPHAS: tuple[float, ...] = (0.004, 0.01, 0.02, 0.04, 0.1, 0.2)

TDC_BUDGETS: tuple[int, ...] = (16, 32, 64, 128, 256, 512)
BIOGEN_BUDGETS: tuple[int, ...] = (16, 32, 64, 128)
M_DRAWS: int = 50

SM8 = [
    "dili",
    "hia_hou",
    "bioavailability_ma",
    "herg",
    "cyp2d6_substrate_carbonmangels",
    "cyp2c9_substrate_carbonmangels",
    "cyp3a4_substrate_carbonmangels",
    "pgp_broccatelli",
]
LG5 = ["bbb_martins", "ames", "cyp2c9_veith", "cyp3a4_veith", "cyp2d6_veith"]
SP4 = ["half_life_obach", "clearance_microsome_az", "vdss_lombardo", "clearance_hepatocyte_az"]
MA5 = ["caco2_wang", "ppbr_az", "lipophilicity_astrazeneca", "ld50_zhu", "solubility_aqsoldb"]


def _clip_prob(v: np.ndarray) -> np.ndarray:
    return np.clip(v, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)


def _eval_pred(y_true: np.ndarray, raw_pred: np.ndarray, metric: str, task: str, is_prob_space: bool = True) -> dict[str, float]:
    is_clf = task == "classification"
    pred = _clip_prob(raw_pred) if (is_clf and is_prob_space) else raw_pred
    off = float(score_metric(y_true, pred, metric))
    out: dict[str, float] = {"official": off, "aligned": float(aligned(off, metric))}
    if is_clf:
        yi = y_true.astype(int)
        brier = brier_score(yi, pred)
        out["loss"] = float(brier)
        out["brier"] = float(brier)
        out["nll"] = float(nll(yi, pred))
        out["ece"] = float(ece(yi, pred))
        out["mae"] = float("nan")
        out["mse"] = float("nan")
    else:
        mae = float(np.mean(np.abs(pred - y_true)))
        mse = float(np.mean((pred - y_true) ** 2))
        out["loss"] = mae
        out["mae"] = mae
        out["mse"] = mse
        out["brier"] = float("nan")
        out["nll"] = float("nan")
        out["ece"] = float("nan")
    return out


def _fast_preprocess_manual_dev(raw: np.ndarray, mask: np.ndarray, dev: torch.device) -> np.ndarray:
    import torch

    with torch.no_grad():
        raw_t = torch.as_tensor(np.array(raw, dtype=np.float64, copy=True), device=dev)
        x_tr = raw_t[torch.as_tensor(mask, dtype=torch.bool, device=dev)]
        if torch.isnan(raw_t).any():
            med = torch.nanmedian(x_tr, dim=0).values
            med = torch.where(torch.isfinite(med), med, torch.zeros_like(med))
            tr_imp = torch.where(torch.isfinite(x_tr), x_tr, med.unsqueeze(0))
            all_imp = torch.where(torch.isfinite(raw_t), raw_t, med.unsqueeze(0))
        else:
            tr_imp = x_tr
            all_imp = raw_t
        q = torch.quantile(tr_imp, torch.tensor([0.01, 0.99], dtype=torch.float64, device=dev), dim=0)
        tr_clip = torch.clamp(tr_imp, q[0], q[1])
        mu = tr_clip.mean(dim=0)
        sd = tr_clip.std(dim=0, correction=0)
        sd_safe = torch.where(sd > 0.0, sd, torch.ones_like(sd))
        all_clip = torch.clamp(all_imp, q[0], q[1])
        out = ((all_clip - mu) / sd_safe).cpu().numpy()
        del raw_t, x_tr, tr_imp, all_imp, tr_clip, all_clip
        return out


def _fast_preprocess_encoder_dev(h_raw: np.ndarray, mask: np.ndarray, dev: torch.device) -> np.ndarray:
    import torch

    with torch.no_grad():
        raw_t = torch.as_tensor(np.array(h_raw, dtype=np.float64, copy=True), device=dev)
        x_tr = raw_t[torch.as_tensor(mask, dtype=torch.bool, device=dev)]
        if torch.isnan(raw_t).any():
            med = torch.nanmedian(x_tr, dim=0).values
            med = torch.where(torch.isfinite(med), med, torch.zeros_like(med))
            x_tr = torch.where(torch.isfinite(x_tr), x_tr, med.unsqueeze(0))
            raw_t = torch.where(torch.isfinite(raw_t), raw_t, med.unsqueeze(0))
        mu = x_tr.mean(dim=0)
        sd = x_tr.std(dim=0, correction=0)
        sd_safe = torch.where(sd > 0.0, sd, torch.ones_like(sd))
        out = ((raw_t - mu) / sd_safe).cpu().numpy()
        del raw_t, x_tr
        return out


def _cholesky_solve_mixed_fp64(a64: torch.Tensor, alpha: float | torch.Tensor, b64: torch.Tensor):
    import torch

    with torch.no_grad():
        is_vec = isinstance(alpha, torch.Tensor)
        m32 = a64.to(torch.float32)
        m32.diagonal().add_(alpha.to(torch.float32) if is_vec else float(alpha))
        l32, info = torch.linalg.cholesky_ex(m32)
        if int(info.item()) != 0:
            m64 = a64.clone()
            m64.diagonal().add_(alpha if is_vec else float(alpha))
            l64 = torch.linalg.cholesky(m64)
            return torch.cholesky_solve(b64, l64), l64.to(torch.float32)
        x0 = torch.cholesky_solve(b64.to(torch.float32), l32).to(torch.float64)
        diag_term = (alpha[:, None] * x0) if is_vec else (float(alpha) * x0)
        r0 = b64 - (a64 @ x0 + diag_term)
        dx = torch.cholesky_solve(r0.to(torch.float32), l32).to(torch.float64)
        return x0 + dx, l32


def _solve_single_ridge_tensors(xf_t, r_t, xe_t, alpha: float = DEFAULT_RIDGE_ALPHA) -> np.ndarray:
    import torch

    with torch.no_grad():
        mx = xf_t.mean(dim=0, keepdim=True)
        xc = xf_t - mx
        xec = xe_t - mx
        mr = float(r_t.mean().item())
        rc = r_t - mr
        n, d = xc.shape
        if n <= d:
            gram = xc @ xc.T
            dual = _cholesky_solve_mixed_fp64(gram, float(alpha), rc[:, None])[0][:, 0]
            pred = mr + (xec @ xc.T) @ dual
        else:
            cov = xc.T @ xc
            w = _cholesky_solve_mixed_fp64(cov, float(alpha), (xc.T @ rc)[:, None])[0][:, 0]
            pred = mr + xec @ w
        return pred.cpu().numpy()


def _solve_ridge_tensors_dev(
    xt, targets: dict[str, np.ndarray], x_evals_t: list, alphas: np.ndarray, dev: torch.device
) -> dict[str, list[np.ndarray]]:
    import torch

    with torch.no_grad():
        mu_x = xt.mean(dim=0, keepdim=True)
        xc = xt - mu_x
        n, d = xc.shape
        t_names = list(targets.keys())
        t_means = [float(np.mean(targets[k])) for k in t_names]
        y_mat = torch.as_tensor(
            np.column_stack([targets[k] - m for k, m in zip(t_names, t_means)]),
            dtype=torch.float64,
            device=dev,
        )
        n_al = len(alphas)
        out_arrs = [[np.empty((xe_t.shape[0], n_al), dtype=np.float64) for xe_t in x_evals_t] for _ in t_names]

        if n <= d:
            k64 = xc @ xc.T
            k_evals = [(xe_t - mu_x) @ xc.T for xe_t in x_evals_t]
            for ai, al in enumerate(alphas):
                dual_mat, _ = _cholesky_solve_mixed_fp64(k64, float(al), y_mat)
                for ei, ke in enumerate(k_evals):
                    pred_e = (ke @ dual_mat).cpu().numpy()
                    for ti in range(len(t_names)):
                        out_arrs[ti][ei][:, ai] = pred_e[:, ti] + t_means[ti]
            del k64, k_evals
        else:
            c64 = xc.T @ xc
            rhs64 = xc.T @ y_mat
            xe_cs = [xe_t - mu_x for xe_t in x_evals_t]
            for ai, al in enumerate(alphas):
                w_mat, _ = _cholesky_solve_mixed_fp64(c64, float(al), rhs64)
                for ei, xec in enumerate(xe_cs):
                    pred_e = (xec @ w_mat).cpu().numpy()
                    for ti in range(len(t_names)):
                        out_arrs[ti][ei][:, ai] = pred_e[:, ti] + t_means[ti]
            del c64, rhs64, xe_cs
        del xc, y_mat
        return {name: out_arrs[ti] for ti, name in enumerate(t_names)}


def _solve_ridge_dev(
    x_tr: np.ndarray, targets: dict[str, np.ndarray], x_evals: list[np.ndarray], alphas: np.ndarray, dev: torch.device
) -> dict[str, list[np.ndarray]]:
    import torch

    with torch.no_grad():
        xt = torch.as_tensor(x_tr, dtype=torch.float64, device=dev)
        xe_ts = [torch.as_tensor(xe, dtype=torch.float64, device=dev) for xe in x_evals]
        res = _solve_ridge_tensors_dev(xt, targets, xe_ts, alphas, dev)
        del xt, xe_ts
        return res


def _gcv_and_loocv_select_dev(
    x_fit: np.ndarray, y_fit: np.ndarray, x_eval: np.ndarray, alphas: np.ndarray, dev: torch.device
) -> dict[str, np.ndarray | float]:
    import torch

    with torch.no_grad():
        xf = torch.as_tensor(x_fit, dtype=torch.float64, device=dev)
        yf = torch.as_tensor(y_fit, dtype=torch.float64, device=dev)
        xe = torch.as_tensor(x_eval, dtype=torch.float64, device=dev)
        mx = xf.mean(dim=0, keepdim=True)
        my = float(yf.mean().item())
        xc = xf - mx
        xec = xe - mx
        yc = yf - my
        n_samples, n_features = xc.shape

        best_gcv, best_loo = float("inf"), float("inf")
        alpha_gcv, alpha_loo = float(alphas[0]), float(alphas[0])
        pred_gcv = np.zeros(len(x_eval), dtype=np.float64)
        pred_loo = np.zeros(len(x_eval), dtype=np.float64)

        if n_samples <= n_features:
            gram_base = xc @ xc.T
            k_eval = xec @ xc.T
            eye_n32 = torch.eye(n_samples, dtype=torch.float32, device=dev)
            for alpha in alphas:
                al = float(alpha)
                dual_col, l32 = _cholesky_solve_mixed_fp64(gram_base, al, yc[:, None])
                dual = dual_col[:, 0]
                res_fit = al * dual
                l_inv32 = torch.linalg.solve_triangular(l32, eye_n32, upper=False)
                inv_diag = torch.sum(l_inv32 * l_inv32, dim=0).to(torch.float64)
                one_minus_h = torch.clamp(al * inv_diag - 1.0 / n_samples, min=1e-6)
                gcv = float((torch.mean(res_fit * res_fit) / (max(float(torch.mean(one_minus_h).item()), 1e-6) ** 2)).item())
                loo = float(torch.mean((res_fit / one_minus_h) ** 2).item())
                if gcv < best_gcv or loo < best_loo:
                    pred = (my + k_eval @ dual).cpu().numpy()
                    if gcv < best_gcv:
                        best_gcv, alpha_gcv, pred_gcv = gcv, al, pred
                    if loo < best_loo:
                        best_loo, alpha_loo, pred_loo = loo, al, pred
            del gram_base, k_eval, eye_n32
        else:
            cov_base = xc.T @ xc
            rhs = xc.T @ yc
            xc_t32 = xc.T.to(torch.float32).contiguous()
            for alpha in alphas:
                al = float(alpha)
                w_col, l32 = _cholesky_solve_mixed_fp64(cov_base, al, rhs[:, None])
                w = w_col[:, 0]
                res_fit = yc - xc @ w
                z_mat32 = torch.linalg.solve_triangular(l32, xc_t32, upper=False)
                h_diag = torch.sum(z_mat32 * z_mat32, dim=0).to(torch.float64)
                one_minus_h = torch.clamp(1.0 - 1.0 / n_samples - h_diag, min=1e-6)
                gcv = float((torch.mean(res_fit * res_fit) / (max(float(torch.mean(one_minus_h).item()), 1e-6) ** 2)).item())
                loo = float(torch.mean((res_fit / one_minus_h) ** 2).item())
                if gcv < best_gcv or loo < best_loo:
                    pred = (my + xec @ w).cpu().numpy()
                    if gcv < best_gcv:
                        best_gcv, alpha_gcv, pred_gcv = gcv, al, pred
                    if loo < best_loo:
                        best_loo, alpha_loo, pred_loo = loo, al, pred
            del cov_base, rhs, xc_t32
        del xf, yf, xe, xc, xec, yc
        return {"alpha_gcv": alpha_gcv, "alpha_loocv": alpha_loo, "pred_gcv": pred_gcv, "pred_loocv": pred_loo}


def _solve_ridge_blocknorm_dev(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, col_lambdas: np.ndarray, dev: torch.device
) -> np.ndarray:
    import torch

    with torch.no_grad():
        xt = torch.as_tensor(x_tr, dtype=torch.float64, device=dev)
        yt = torch.as_tensor(y_tr, dtype=torch.float64, device=dev)
        xe = torch.as_tensor(x_te, dtype=torch.float64, device=dev)
        lam_t = torch.as_tensor(col_lambdas, dtype=torch.float64, device=dev)
        mu_x = xt.mean(dim=0, keepdim=True)
        xc = xt - mu_x
        xec = xe - mu_x
        my = float(yt.mean().item())
        yc = yt - my
        n, d = xc.shape
        inv_l = 1.0 / lam_t
        if n <= d:
            xc_s = xc * inv_l[None, :]
            gram = xc_s @ xc.T
            dual = _cholesky_solve_mixed_fp64(gram, 1.0, yc[:, None])[0][:, 0]
            w = (xc.T @ dual) * inv_l
        else:
            cov = xc.T @ xc
            w = _cholesky_solve_mixed_fp64(cov, lam_t, (xc.T @ yc)[:, None])[0][:, 0]
        out = (my + xec @ w).cpu().numpy()
        del xt, yt, xe, lam_t, xc, xec, yc
        return out


def _fit_pls1_multi_dev(
    x_tr: np.ndarray, y_tr: np.ndarray, x_evals: list[np.ndarray], comps: tuple[int, ...], dev: torch.device
) -> list[np.ndarray]:
    import torch

    with torch.no_grad():
        xt = torch.as_tensor(x_tr, dtype=torch.float64, device=dev)
        yt = torch.as_tensor(y_tr, dtype=torch.float64, device=dev)
        mx = xt.mean(dim=0, keepdim=True)
        my = float(yt.mean().item())
        xk = xt - mx
        yk = yt - my
        max_k = min(max(comps), xt.shape[1], xt.shape[0] - 1)
        xe_c = [torch.as_tensor(xe, dtype=torch.float64, device=dev) - mx for xe in x_evals]
        preds = [np.full((len(xe), len(comps)), my, dtype=np.float64) for xe in x_evals]
        comp_to_j = {c: j for j, c in enumerate(comps)}

        w_l, p_l, q_l = [], [], []
        cur_preds = [np.full(len(xe), my, dtype=np.float64) for xe in x_evals]
        for k in range(1, max_k + 1):
            w = xk.T @ yk
            wn = float(torch.linalg.norm(w).item())
            if wn < 1e-12:
                for c, j in comp_to_j.items():
                    if c >= k:
                        for ei in range(len(x_evals)):
                            preds[ei][:, j] = cur_preds[ei]
                break
            w = w / wn
            t = xk @ w
            tt = torch.dot(t, t)
            p = (xk.T @ t) / tt
            q = torch.dot(yk, t) / tt
            xk = xk - torch.outer(t, p)
            yk = yk - t * q
            w_l.append(w)
            p_l.append(p)
            q_l.append(q)
            if k in comp_to_j:
                wm = torch.stack(w_l, dim=1)
                pm = torch.stack(p_l, dim=1)
                qm = torch.stack(q_l)
                beta = torch.linalg.solve(pm.T @ wm, qm)
                coef = wm @ beta
                j = comp_to_j[k]
                for ei, xec in enumerate(xe_c):
                    cur_preds[ei] = (my + xec @ coef).cpu().numpy()
                    preds[ei][:, j] = cur_preds[ei]
        for c, j in comp_to_j.items():
            if c > max_k:
                for ei in range(len(x_evals)):
                    preds[ei][:, j] = cur_preds[ei]
        del xt, yt, xk, yk, xe_c
        return preds


def _fista_loop(xc, g_mat, xty, lam_l2, l_col, thr, n_iters: int):
    import torch

    with torch.no_grad():
        n = float(xc.shape[0])
        d = xc.shape[1]
        k = xty.shape[1]
        use_gram = g_mat.shape[0] > 0
        w = torch.zeros((d, k), dtype=xc.dtype, device=xc.device)
        z = torch.zeros((d, k), dtype=xc.dtype, device=xc.device)
        t_mom = torch.ones(k, dtype=xc.dtype, device=xc.device)
        inv_l = (1.0 / l_col).unsqueeze(0)
        lam2_r = lam_l2.unsqueeze(0)
        for it in range(n_iters):
            grad_data = (g_mat @ z) if use_gram else ((xc.T @ (xc @ z)) / n)
            grad = grad_data - xty + lam2_r * z
            u = z - grad * inv_l
            w_next = torch.sign(u) * torch.clamp(torch.abs(u) - thr, min=0.0)
            restart = torch.sum((z - w_next) * (w_next - w), dim=0) > 0.0
            t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t_mom * t_mom))
            t_next = torch.where(restart, torch.ones_like(t_next), t_next)
            beta = torch.where(restart, torch.zeros_like(t_next), (t_mom - 1.0) / t_next)
            z = w_next + beta.unsqueeze(0) * (w_next - w)
            if (it + 1) % 100 == 0 and float(torch.max(torch.abs(w_next - w)).item()) < 1e-6:
                w = w_next
                break
            w = w_next
            t_mom = t_next
        return w


def _fit_lasso_enet_fista_dev(
    x_tr: np.ndarray,
    r_tr: np.ndarray,
    x_evals: list[np.ndarray],
    alphas: tuple[float, ...],
    l1_ratio: float,
    dev: torch.device,
    n_iters: int = 800,
) -> list[np.ndarray]:
    import torch

    with torch.no_grad():
        r_mean = float(np.mean(r_tr))
        r_sd = max(float(np.std(r_tr)), 1e-8)
        xt = torch.as_tensor(x_tr, dtype=torch.float64, device=dev)
        mx = xt.mean(dim=0, keepdim=True)
        xc = xt - mx
        n, d = xc.shape
        yn = (torch.as_tensor(r_tr, dtype=torch.float64, device=dev) - r_mean) / r_sd

        use_gram = n > d
        g64 = ((xc.T @ xc) / float(n)) if use_gram else torch.empty((0, 0), dtype=torch.float64, device=dev)
        xty = ((xc.T @ yn) / float(n))[:, None]

        gen = torch.Generator(device=dev).manual_seed(42)
        v = torch.randn(d, dtype=torch.float64, device=dev, generator=gen)
        v = v / torch.linalg.norm(v)
        l_est = 1.0
        for _ in range(20):
            v = (g64 @ v) if use_gram else ((xc.T @ (xc @ v)) / float(n))
            l_est = float(torch.linalg.norm(v).item())
            if l_est > 0:
                v = v / l_est
        l_0 = max(l_est * 1.02, 1e-6)

        al_t = torch.as_tensor(alphas, dtype=torch.float64, device=dev)
        lam_l1 = l1_ratio * al_t
        lam_l2 = (1.0 - l1_ratio) * al_t
        l_col = l_0 + lam_l2
        thr = (lam_l1 / l_col)[None, :]

        w = _fista_loop(xc, g64, xty, lam_l2, l_col, thr, n_iters)
        w_scaled = w * r_sd
        outs = [
            (r_mean + (torch.as_tensor(xe, dtype=torch.float64, device=dev) - mx) @ w_scaled).cpu().numpy()
            for xe in x_evals
        ]
        del xt, xc, yn, g64, xty, w, w_scaled
        return outs


def _fit_huber_dev(
    x_tr: np.ndarray, r_tr: np.ndarray, x_te: np.ndarray, dev: torch.device, lam: float = DEFAULT_RIDGE_ALPHA, delta: float = 1.35
) -> np.ndarray:
    import torch

    r_sd = max(float(np.std(r_tr)), 1e-8)
    mad = max(1.4826 * float(np.median(np.abs(r_tr - np.median(r_tr)))), 0.05 * r_sd, 1e-6)
    rn = torch.as_tensor(r_tr / mad, dtype=torch.float64, device=dev)
    xt = torch.as_tensor(x_tr, dtype=torch.float64, device=dev)
    xe = torch.as_tensor(x_te, dtype=torch.float64, device=dev)
    d = xt.shape[1]
    wb = torch.zeros(d + 1, dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([wb], lr=1.0, max_iter=80, line_search_fn="strong_wolfe", tolerance_grad=1e-6)

    def closure():
        opt.zero_grad()
        w = wb[:d]
        b = wb[d]
        u = (xt @ w + b) - rn
        au = torch.abs(u)
        loss_i = torch.where(au <= delta, 0.5 * u * u, delta * (au - 0.5 * delta))
        loss = torch.sum(loss_i) + 0.5 * lam * torch.dot(w, w)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        pred = ((xe @ wb[:d] + wb[d]) * mad).cpu().numpy()
    del xt, xe, rn, wb
    return pred


def _fit_logit_offset_dev(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    logit_p_tr: np.ndarray,
    x_evals: list[np.ndarray],
    logit_p_evals: list[np.ndarray],
    alphas: tuple[float, ...],
    dev: torch.device,
) -> list[np.ndarray]:
    import torch

    xt = torch.as_tensor(x_tr, dtype=torch.float64, device=dev)
    yt = torch.as_tensor(y_tr, dtype=torch.float64, device=dev)
    lpt = torch.as_tensor(logit_p_tr, dtype=torch.float64, device=dev)
    xes = [torch.as_tensor(xe, dtype=torch.float64, device=dev) for xe in x_evals]
    lpes = [torch.as_tensor(lp, dtype=torch.float64, device=dev) for lp in logit_p_evals]
    d = xt.shape[1]
    out_mats = [np.empty((len(xe), len(alphas)), dtype=np.float64) for xe in x_evals]

    wb = torch.zeros(d + 1, dtype=torch.float64, device=dev, requires_grad=True)
    for j in reversed(range(len(alphas))):
        lam = float(alphas[j])
        opt = torch.optim.LBFGS([wb], lr=1.0, max_iter=60, line_search_fn="strong_wolfe", tolerance_grad=1e-7)

        def closure():
            opt.zero_grad()
            w = wb[:d]
            b = wb[d]
            z = lpt + xt @ w + b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yt, reduction="sum") + 0.5 * lam * (w * w).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            for ei, (xe, lpe) in enumerate(zip(xes, lpes)):
                prob = torch.sigmoid(lpe + xe @ wb[:d] + wb[d]).cpu().numpy()
                out_mats[ei][:, j] = _clip_prob(prob)
    del xt, yt, lpt, xes, lpes, wb
    return out_mats


def _fit_krr_dev(
    x_tr: np.ndarray,
    r_tr: np.ndarray,
    x_va: np.ndarray | None,
    x_te: np.ndarray,
    seed: int,
    full_grid: bool,
    dev: torch.device,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    import torch

    with torch.no_grad():
        xt = torch.as_tensor(x_tr, dtype=torch.float64, device=dev)
        yt = torch.as_tensor(r_tr, dtype=torch.float64, device=dev)
        xe = torch.as_tensor(x_te, dtype=torch.float64, device=dev)
        xv = torch.as_tensor(x_va, dtype=torch.float64, device=dev) if (full_grid and x_va is not None) else None

        ym = float(yt.mean().item())
        yc = yt - ym
        d_act = max(float((xt.std(dim=0, correction=0) > 1e-8).sum().item()), 1.0)

        tr_sq = (xt * xt).sum(dim=1, keepdim=True)
        te_sq = (xe * xe).sum(dim=1, keepdim=True)
        d_tr = torch.clamp(tr_sq + tr_sq.T - 2.0 * (xt @ xt.T), min=0.0)
        d_te = torch.clamp(te_sq + tr_sq.T - 2.0 * (xe @ xt.T), min=0.0)
        d_va = None
        if xv is not None:
            va_sq = (xv * xv).sum(dim=1, keepdim=True)
            d_va = torch.clamp(va_sq + tr_sq.T - 2.0 * (xv @ xt.T), min=0.0)

        rng = np.random.default_rng(seed)
        idx_sub = torch.as_tensor(rng.choice(len(x_tr), size=min(1000, len(x_tr)), replace=False), dtype=torch.long, device=dev)
        d_sub = d_tr[idx_sub][:, idx_sub]
        tri = torch.triu_indices(len(idx_sub), len(idx_sub), offset=1, device=dev)
        med_d2 = float(torch.median(d_sub[tri[0], tri[1]]).item()) if len(idx_sub) > 1 else d_act
        gam_med = 1.0 / med_d2 if med_d2 > 0.0 else 1.0 / d_act

        k_med = torch.exp(-gam_med * d_tr)
        dual_med = _cholesky_solve_mixed_fp64(k_med, 1.0, yc[:, None])[0][:, 0]
        pred_med = (ym + torch.exp(-gam_med * d_te) @ dual_med).cpu().numpy()
        del k_med, dual_med, d_sub

        if full_grid:
            n_cands = len(KRR_GAMMA_MULTS) * len(KRR_ALPHAS)
            te_out = np.empty((len(x_te), n_cands), dtype=np.float64)
            va_out = np.empty((len(x_va), n_cands), dtype=np.float64) if xv is not None else None
            na = len(KRR_ALPHAS)
            for gi, gm in enumerate(KRR_GAMMA_MULTS):
                gv = gm / d_act
                k_tr = torch.exp(-gv * d_tr)
                k_te = torch.exp(-gv * d_te)
                k_va = torch.exp(-gv * d_va) if (va_out is not None and d_va is not None) else None
                for ai, al in enumerate(KRR_ALPHAS):
                    dual = _cholesky_solve_mixed_fp64(k_tr, float(al), yc[:, None])[0][:, 0]
                    te_out[:, gi * na + ai] = (ym + k_te @ dual).cpu().numpy()
                    if va_out is not None and k_va is not None:
                        va_out[:, gi * na + ai] = (ym + k_va @ dual).cpu().numpy()
                del k_tr, k_te, k_va
        else:
            gv = 1.0 / d_act
            k_def = torch.exp(-gv * d_tr)
            dual_def = _cholesky_solve_mixed_fp64(k_def, 1.0, yc[:, None])[0][:, 0]
            te_out = (ym + torch.exp(-gv * d_te) @ dual_def).cpu().numpy()[:, None]
            va_out = None
            del k_def, dual_def

        del xt, yt, xe, xv, yc, d_tr, d_te, d_va
        return va_out, te_out, pred_med


def _fit_lgbm_suite(
    x_tr: np.ndarray,
    target_tr: np.ndarray,
    x_va: np.ndarray | None,
    x_te: np.ndarray,
    seed: int,
    is_binary_label: bool = False,
    full_grid: bool = True,
    n_threads: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    import lightgbm as lgb

    obj = "binary" if is_binary_label else "regression"
    base_params = {
        "objective": obj,
        "max_bin": 63,
        "feature_pre_filter": False,
        "verbose": -1,
        "n_jobs": n_threads,
        "seed": 1000 + seed,
    }
    dtrain = lgb.Dataset(x_tr, label=target_tr, params=base_params, free_raw_data=False).construct()
    bst_def = lgb.train(
        {**base_params, "learning_rate": 0.1, "num_leaves": 31, "min_child_samples": min(20, max(2, len(x_tr) // 10))},
        dtrain,
        num_boost_round=100,
    )
    te_def = bst_def.predict(x_te).astype(np.float64)

    if not full_grid:
        bst_gf = lgb.train(
            {
                **base_params,
                "learning_rate": 0.1,
                "num_leaves": 31,
                "min_child_samples": min(10, max(2, len(x_tr) // 5)),
                "colsample_bytree": 0.6,
                "subsample": 0.8,
                "subsample_freq": 1,
            },
            dtrain,
            num_boost_round=100,
        )
        return te_def, bst_gf.predict(x_te).astype(np.float64), None, None

    n_cfg = len(LGBM_BASE_CONFIGS) * len(LGBM_TREES)
    te_grid = np.empty((len(x_te), n_cfg), dtype=np.float64)
    va_grid = np.empty((len(x_va), n_cfg), dtype=np.float64) if x_va is not None else None
    col = 0
    for lr, leaves, mcs in LGBM_BASE_CONFIGS:
        mcs_eff = min(mcs, max(2, len(x_tr) // 5))
        bst = lgb.train(
            {
                **base_params,
                "learning_rate": lr,
                "num_leaves": leaves,
                "min_child_samples": mcs_eff,
                "colsample_bytree": 0.6,
                "subsample": 0.8,
                "subsample_freq": 1,
            },
            dtrain,
            num_boost_round=max(LGBM_TREES),
        )
        for nt in LGBM_TREES:
            te_grid[:, col] = bst.predict(x_te, num_iteration=nt).astype(np.float64)
            if va_grid is not None and x_va is not None:
                va_grid[:, col] = bst.predict(x_va, num_iteration=nt).astype(np.float64)
            col += 1
    return te_def, te_grid[:, IDX_LGBM_GRID_DEF], va_grid, te_grid


def _eval_loss_vec(y_true: np.ndarray, pred_mat: np.ndarray, is_clf: bool) -> np.ndarray:
    if pred_mat.ndim == 1:
        pred_mat = pred_mat[:, None]
    if is_clf:
        p = _clip_prob(pred_mat)
        return np.mean((p - y_true[:, None]) ** 2, axis=0)
    return np.mean(np.abs(pred_mat - y_true[:, None]), axis=0)


def _eval_off_vec(y_true: np.ndarray, pred_mat: np.ndarray, is_clf: bool, metric: str) -> np.ndarray:
    if pred_mat.ndim == 1:
        pred_mat = pred_mat[:, None]
    out = np.empty(pred_mat.shape[1], dtype=np.float64)
    for k in range(pred_mat.shape[1]):
        v = _clip_prob(pred_mat[:, k]) if is_clf else pred_mat[:, k]
        out[k] = float(score_metric(y_true, v, metric))
    return out


def _score_rows_vec(y_sub: np.ndarray, p_raw: np.ndarray, metric: str, is_clf: bool) -> np.ndarray:
    p_arr = _clip_prob(p_raw) if is_clf else p_raw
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


def _sample_val_indices_loss(rng: np.random.Generator, n_va: int, y_va: np.ndarray, budget: int, is_clf: bool) -> np.ndarray:
    if budget >= n_va:
        return np.arange(n_va, dtype=np.int64)
    if not is_clf:
        return rng.choice(n_va, size=budget, replace=False)
    pos_idx = np.flatnonzero(y_va > 0.5)
    neg_idx = np.flatnonzero(y_va <= 0.5)
    for _ in range(200):
        cand = rng.choice(n_va, size=budget, replace=False)
        n_pos = int((y_va[cand] > 0.5).sum())
        if 2 <= n_pos <= budget - 2:
            return cand
    k_pos = int(np.clip(round(budget * len(pos_idx) / n_va), 2, min(len(pos_idx), budget - 2)))
    k_neg = budget - k_pos
    out = np.concatenate([rng.choice(pos_idx, size=k_pos, replace=False), rng.choice(neg_idx, size=k_neg, replace=False)])
    rng.shuffle(out)
    return out


def _sample_val_subsets_off(y_va: np.ndarray, is_clf: bool, n_sub: int, m_draws: int, base_seed: int) -> list[np.ndarray]:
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


def _select_min_idx(losses: np.ndarray, tie_pref: int = 0) -> int:
    mv = float(np.min(losses))
    cands = np.flatnonzero(losses <= mv + 1e-12)
    return tie_pref if tie_pref in cands else int(cands[0])


# ---------------------------------------------------------------------------
# Subcommand 1: is-ablations
# ---------------------------------------------------------------------------


def _evaluate_anchor_split(
    anchor: str,
    ds: str,
    seed: int,
    task: str,
    metric: str,
    y_all: np.ndarray,
    fit_mask: np.ndarray,
    va_mask: np.ndarray | None,
    te_mask: np.ndarray,
    m_std: np.ndarray,
    groups: np.ndarray,
    p_raw: np.ndarray,
    oof_raw: np.ndarray | None,
    h_raw: np.ndarray | None,
    run_feature_subsets: bool,
    run_nonlinear_suite: bool,
    run_val_selection_ablations: bool,
    dev: torch.device,
    foldin_fast_only: bool = False,
    val_tuning_only: bool = False,
) -> tuple[list[dict], list[dict], list[dict]]:
    import torch

    is_clf = task == "classification"
    has_val = va_mask is not None and bool(va_mask.any())
    y_fit = y_all[fit_mask]
    y_te = y_all[te_mask]
    x_fit = m_std[fit_mask]
    x_te = m_std[te_mask]
    y_va = y_all[va_mask] if has_val else None
    x_va = m_std[va_mask] if has_val else None

    p_all = _clip_prob(p_raw.astype(np.float64)) if is_clf else p_raw.astype(np.float64).copy()
    p_fit, p_te = p_all[fit_mask], p_all[te_mask]
    p_va = p_all[va_mask] if has_val else None
    r_is_fit = y_fit - p_fit

    rows: list[dict] = []
    pen_rows: list[dict] = []
    vr_rows: list[dict] = []

    def _rec(axis: str, method: str, pred_te: np.ndarray, is_prob_space: bool = True, extra: str = "") -> None:
        ev = _eval_pred(y_te, pred_te, metric, task, is_prob_space=is_prob_space)
        rows.append(
            {
                "anchor": anchor,
                "dataset": ds,
                "task": task,
                "metric": metric,
                "seed": seed,
                "n_fit": int(fit_mask.sum()),
                "axis": axis,
                "method": method,
                "extra": extra,
                **ev,
            }
        )

    x_fit_t = torch.as_tensor(x_fit, dtype=torch.float64, device=dev)
    x_te_t = torch.as_tensor(x_te, dtype=torch.float64, device=dev)
    x_va_t = torch.as_tensor(x_va, dtype=torch.float64, device=dev) if (has_val and x_va is not None) else None

    targets_ridge: dict[str, np.ndarray] = {"y": y_fit, "p": p_fit, "r_is": r_is_fit}
    if oof_raw is not None and np.all(np.isfinite(oof_raw[fit_mask])):
        p_oof_fit = _clip_prob(oof_raw[fit_mask].astype(np.float64)) if is_clf else oof_raw[fit_mask].astype(np.float64)
        targets_ridge["r_oof"] = y_fit - p_oof_fit

    rng_perm = np.random.default_rng(10_000 + seed * 31 + sum(ord(c) for c in ds))
    targets_ridge["r_perm"] = r_is_fit[rng_perm.permutation(len(r_is_fit))]

    eval_xs_t = [x_va_t, x_te_t] if (has_val and x_va_t is not None) else [x_te_t]
    rg = _solve_ridge_tensors_dev(x_fit_t, targets_ridge, eval_xs_t, ALPHAS_16, dev)
    idx_te = 1 if has_val else 0

    ry_te_mat = rg["y"][idx_te]
    rp_te_mat = rg["p"][idx_te]
    rr_te_mat = rg["r_is"][idx_te]
    gric_te_mat = p_te[:, None] + rr_te_mat

    ry_va_mat = rg["y"][0] if has_val else None
    rr_va_mat = rg["r_is"][0] if has_val else None
    gric_va_mat = (p_va[:, None] + rr_va_mat) if has_val else None

    gric_te = gric_te_mat[:, IDX_3000_16]
    feat_te = ry_te_mat[:, IDX_3000_16]

    _rec("Axis1_CorrectorFamily", "GRiC_Ridge_Fixed", gric_te)
    _rec("Axis2_TargetDirection", "Bare_GNN", p_te)
    _rec("Axis2_TargetDirection", "Feat_Ridge_Fixed", feat_te)
    _rec("Axis2_TargetDirection", "Label_Offset", p_te + (feat_te - float(np.mean(y_fit))))
    _rec("Axis2_TargetDirection", "Permuted_Resid", p_te + rg["r_perm"][idx_te][:, IDX_3000_16])

    ym_f = float(np.mean(y_fit))
    pm_f = float(np.mean(p_fit))
    rm_f = ym_f - pm_f
    yc_f = y_fit - ym_f
    rc_f = yc_f - (p_fit - pm_f)
    rg_dir = _solve_ridge_tensors_dev(x_fit_t, {"rc": rc_f, "yc": yc_f}, [x_fit_t, x_te_t], np.array([DEFAULT_RIDGE_ALPHA]), dev)
    rms_res = float(np.sqrt(np.mean(rg_dir["rc"][0][:, 0] ** 2)))
    rms_lbl = float(np.sqrt(np.mean(rg_dir["yc"][0][:, 0] ** 2)))
    rms_min = min(rms_res, rms_lbl)
    sc_res = rms_min / rms_res if rms_res > 1e-12 else 0.0
    sc_lbl = rms_min / rms_lbl if rms_lbl > 1e-12 else 0.0
    _rec("Axis2_TargetDirection", "Equal_RMS_Resid_Dir", p_te + rm_f + sc_res * rg_dir["rc"][1][:, 0])
    _rec("Axis2_TargetDirection", "Equal_RMS_Label_Dir", p_te + rm_f + sc_lbl * rg_dir["yc"][1][:, 0])

    if h_raw is not None:
        h_std = _fast_preprocess_encoder_dev(h_raw, fit_mask, dev)
        self_h_te = _solve_ridge_dev(h_std[fit_mask], {"r": r_is_fit}, [h_std[te_mask]], np.array([DEFAULT_RIDGE_ALPHA]), dev)["r"][0][:, 0]
        _rec("Axis2_TargetDirection", "Self_h", p_te + self_h_te)

    _rec("Axis3_CombinationStructure", "Equal_Avg_Fixed", 0.5 * p_te + 0.5 * feat_te)
    rg_fit_3000 = _solve_ridge_tensors_dev(x_fit_t, {"y": y_fit, "p": p_fit}, [x_fit_t], np.array([DEFAULT_RIDGE_ALPHA]), dev)
    p_c = p_fit - pm_f
    denom_fg = float(p_c @ (p_fit - rg_fit_3000["p"][0][:, 0]))
    a_free = float((p_c @ (y_fit - rg_fit_3000["y"][0][:, 0])) / denom_fg) if abs(denom_fg) > 1e-12 else 1.0
    _rec("Axis3_CombinationStructure", "Free_Alpha_FixedLam", feat_te + a_free * (p_te - rp_te_mat[:, IDX_3000_16]), extra=f"alpha={a_free:.4f}")

    p_sd = float(np.std(p_fit))
    p_sd_safe = p_sd if p_sd > 1e-8 else 1.0
    p_fit_t = torch.as_tensor(p_fit, dtype=torch.float64, device=dev)
    p_te_t = torch.as_tensor(p_te, dtype=torch.float64, device=dev)

    stk_std_fit_t = torch.cat([((p_fit_t - pm_f) / p_sd_safe)[:, None], x_fit_t], dim=1)
    stk_std_te_t = torch.cat([((p_te_t - pm_f) / p_sd_safe)[:, None], x_te_t], dim=1)
    stk_std_te = _solve_ridge_tensors_dev(stk_std_fit_t, {"y": y_fit}, [stk_std_te_t], np.array([DEFAULT_RIDGE_ALPHA]), dev)["y"][0][:, 0]
    del stk_std_fit_t, stk_std_te_t

    stk_raw_fit_t = torch.cat([p_fit_t[:, None], x_fit_t], dim=1)
    stk_raw_te_t = torch.cat([p_te_t[:, None], x_te_t], dim=1)
    stk_raw_te = _solve_ridge_tensors_dev(stk_raw_fit_t, {"y": y_fit}, [stk_raw_te_t], np.array([DEFAULT_RIDGE_ALPHA]), dev)["y"][0][:, 0]
    del stk_raw_fit_t, stk_raw_te_t, p_fit_t, p_te_t

    _rec("Axis3_CombinationStructure", "Stacking_IS_Std_Fixed", stk_std_te)
    _rec("Axis3_CombinationStructure", "Stacking_IS_Raw_Fixed", stk_raw_te)

    if h_raw is not None:
        h_fit_t = torch.as_tensor(h_std[fit_mask], dtype=torch.float64, device=dev)
        h_te_t = torch.as_tensor(h_std[te_mask], dtype=torch.float64, device=dev)
        hm_fit_t = torch.cat([h_fit_t, x_fit_t], dim=1)
        hm_te_t = torch.cat([h_te_t, x_te_t], dim=1)
        hm_res = _solve_ridge_tensors_dev(hm_fit_t, {"y": y_fit, "r": r_is_fit}, [hm_te_t], np.array([DEFAULT_RIDGE_ALPHA]), dev)
        del h_fit_t, h_te_t, hm_fit_t, hm_te_t
        _rec("Axis3_CombinationStructure", "Concat_Fixed", hm_res["y"][0][:, 0])
        _rec("Axis3_CombinationStructure", "Joint_mh_Res_Fixed", p_te + hm_res["r"][0][:, 0])

    del x_fit_t, x_te_t, x_va_t
    if foldin_fast_only:
        return rows, pen_rows, vr_rows

    _rec("Axis7_ResidualSource", "GRiC_IS_Fixed", gric_te)
    if "r_oof" in rg:
        _rec("Axis7_ResidualSource", "GRiC_OOF_Fixed", p_te + rg["r_oof"][idx_te][:, IDX_3000_16])

    pls_evals = [x_va, x_te] if (run_val_selection_ablations and has_val and x_va is not None) else [x_te]
    pls_outs = _fit_pls1_multi_dev(x_fit, r_is_fit, pls_evals, PLS_COMPONENTS, dev)
    pls_te_off = pls_outs[-1]
    _rec("Axis1_CorrectorFamily", "PLS_Fixed4", p_te + pls_te_off[:, PLS_COMPONENTS.index(4)])
    _rec("Axis1_CorrectorFamily", "PLS_Fixed8", p_te + pls_te_off[:, PLS_COMPONENTS.index(8)])
    if run_val_selection_ablations and has_val and y_va is not None and p_va is not None:
        pls_va_mat = p_va[:, None] + pls_outs[0]
        pls_te_mat = p_te[:, None] + pls_te_off
        best_i = _select_min_idx(_eval_loss_vec(y_va, pls_va_mat, is_clf), tie_pref=PLS_COMPONENTS.index(4))
        _rec("Axis1_CorrectorFamily", "PLS_ValTuned", pls_te_mat[:, best_i], extra=f"n_comp={PLS_COMPONENTS[best_i]}")

    las_alphas = LASSO_ALPHAS if (run_val_selection_ablations and has_val) else (0.01,)
    las_outs = _fit_lasso_enet_fista_dev(x_fit, r_is_fit, pls_evals, las_alphas, l1_ratio=1.0, dev=dev)
    idx_lfix = las_alphas.index(0.01)
    _rec("Axis1_CorrectorFamily", "Lasso_Fixed", p_te + las_outs[-1][:, idx_lfix])
    if run_val_selection_ablations and has_val and y_va is not None and p_va is not None:
        best_i = _select_min_idx(_eval_loss_vec(y_va, p_va[:, None] + las_outs[0], is_clf), tie_pref=idx_lfix)
        _rec("Axis1_CorrectorFamily", "Lasso_ValTuned", (p_te[:, None] + las_outs[-1])[:, best_i], extra=f"alpha={las_alphas[best_i]}")

    en_alphas = ENET_ALPHAS if (run_val_selection_ablations and has_val) else (0.02,)
    en_outs = _fit_lasso_enet_fista_dev(x_fit, r_is_fit, pls_evals, en_alphas, l1_ratio=0.5, dev=dev)
    idx_efix = en_alphas.index(0.02)
    _rec("Axis1_CorrectorFamily", "ElasticNet_Fixed", p_te + en_outs[-1][:, idx_efix])
    if run_val_selection_ablations and has_val and y_va is not None and p_va is not None:
        best_i = _select_min_idx(_eval_loss_vec(y_va, p_va[:, None] + en_outs[0], is_clf), tie_pref=idx_efix)
        _rec("Axis1_CorrectorFamily", "ElasticNet_ValTuned", (p_te[:, None] + en_outs[-1])[:, best_i], extra=f"alpha={en_alphas[best_i]}")

    if not val_tuning_only:
        _rec("Axis1_CorrectorFamily", "Huber_Fixed", p_te + _fit_huber_dev(x_fit, r_is_fit, x_te, dev, lam=DEFAULT_RIDGE_ALPHA))
        krr_full = bool(has_val and run_nonlinear_suite)
        krr_va_off, krr_te_off, krr_med_off = _fit_krr_dev(x_fit, r_is_fit, x_va, x_te, seed, full_grid=krr_full, dev=dev)
        if krr_full:
            krr_te_mat = p_te[:, None] + krr_te_off
            _rec("Axis1_CorrectorFamily", "KRR_RBF_Fixed", krr_te_mat[:, IDX_KRR_DEF])
            _rec("Axis1_CorrectorFamily", "KRR_RBF_MedianHeur", p_te + krr_med_off)
            if y_va is not None and krr_va_off is not None and p_va is not None:
                krr_va_mat = p_va[:, None] + krr_va_off
                best_i = _select_min_idx(_eval_loss_vec(y_va, krr_va_mat, is_clf), tie_pref=IDX_KRR_DEF)
                _rec("Axis1_CorrectorFamily", "KRR_RBF_ValTuned", krr_te_mat[:, best_i])
            else:
                krr_va_mat = None
        else:
            _rec("Axis1_CorrectorFamily", "KRR_RBF_Fixed", p_te + krr_te_off[:, 0])
            _rec("Axis1_CorrectorFamily", "KRR_RBF_MedianHeur", p_te + krr_med_off)
            krr_te_mat = None
            krr_va_mat = None

        lgb_full = bool(has_val and run_nonlinear_suite)
        lgb_def_te_off, lgb_gf_te_off, lgb_va_off, lgb_te_off = _fit_lgbm_suite(
            x_fit, r_is_fit, x_va, x_te, seed, is_binary_label=False, full_grid=lgb_full, n_threads=6
        )
        lgb_def_te = p_te + lgb_def_te_off
        _rec("Axis1_CorrectorFamily", "LGBM_Res_Default", lgb_def_te)
        _rec("Axis1_CorrectorFamily", "LGBM_Res_GridFixed", p_te + lgb_gf_te_off)
        if lgb_full and y_va is not None and lgb_va_off is not None and lgb_te_off is not None and p_va is not None:
            lgb_va_mat = p_va[:, None] + lgb_va_off
            lgb_te_mat = p_te[:, None] + lgb_te_off
            best_i = _select_min_idx(_eval_loss_vec(y_va, lgb_va_mat, is_clf), tie_pref=IDX_LGBM_GRID_DEF)
            _rec("Axis1_CorrectorFamily", "LGBM_Res_ValTuned", lgb_te_mat[:, best_i])
        else:
            lgb_va_mat = None
            lgb_te_mat = None
    else:
        krr_te_mat = krr_va_mat = lgb_va_mat = lgb_te_mat = None
        lgb_def_te = np.empty(0)

    if run_feature_subsets:
        families = ("rdkit2d", "ecfp", "maccs", "avalon", "erg")
        xf_t = torch.as_tensor(x_fit, dtype=torch.float64, device=dev)
        xe_t = torch.as_tensor(x_te, dtype=torch.float64, device=dev)
        r_t = torch.as_tensor(r_is_fit, dtype=torch.float64, device=dev)
        for fam in families:
            keep_t = torch.as_tensor(groups != fam, dtype=torch.bool, device=dev)
            drop_te = _solve_single_ridge_tensors(xf_t[:, keep_t], r_t, xe_t[:, keep_t], DEFAULT_RIDGE_ALPHA)
            _rec("Axis4_DescriptorSubsets", f"Drop_{fam}", p_te + drop_te)
        for fam in ("ecfp", "rdkit2d"):
            keep_t = torch.as_tensor(groups == fam, dtype=torch.bool, device=dev)
            only_te = _solve_single_ridge_tensors(xf_t[:, keep_t], r_t, xe_t[:, keep_t], DEFAULT_RIDGE_ALPHA)
            _rec("Axis4_DescriptorSubsets", f"Only_{fam}", p_te + only_te)
        del xf_t, xe_t, r_t

        col_sd = np.std(x_fit, axis=0, ddof=0) > 1e-8
        lam_vec_prop = np.ones(x_fit.shape[1], dtype=np.float64) * DEFAULT_RIDGE_ALPHA
        lam_vec_62 = np.ones(x_fit.shape[1], dtype=np.float64) * DEFAULT_RIDGE_ALPHA
        for fam in families:
            f_mask = groups == fam
            d_act_g = max(int((f_mask & col_sd).sum()), 1)
            lam_vec_prop[f_mask] = (DEFAULT_RIDGE_ALPHA / 2423.0) * float(d_act_g)
            lam_vec_62[f_mask] = 6.2 * float(d_act_g)
        _rec("Axis4_DescriptorSubsets", "BlockNorm_124", p_te + _solve_ridge_blocknorm_dev(x_fit, r_is_fit, x_te, lam_vec_prop, dev))
        _rec("Axis4_DescriptorSubsets", "BlockNorm_62", p_te + _solve_ridge_blocknorm_dev(x_fit, r_is_fit, x_te, lam_vec_62, dev))

    if is_clf:
        _rec("Axis5_BinarySpace", "Prob_Clip", gric_te)
        logit_p_te = np.log(p_te / (1.0 - p_te))
        _rec("Axis5_BinarySpace", "Logit_Add_Linear", _clip_prob(expit(logit_p_te + rr_te_mat[:, IDX_3000_16])))
        logit_p_fit = np.log(p_fit / (1.0 - p_fit))
        if has_val and x_va is not None and p_va is not None and y_va is not None:
            logit_p_va = np.log(p_va / (1.0 - p_va))
            loff_va, loff_te = _fit_logit_offset_dev(
                x_fit, y_fit, logit_p_fit, [x_va, x_te], [logit_p_va, logit_p_te], PENALTY_GRID_8, dev
            )
            _rec("Axis5_BinarySpace", "BCE_LogitOffset_Fixed", loff_te[:, IDX_3000_8])
            best_i = _select_min_idx(_eval_loss_vec(y_va, loff_va, True), tie_pref=IDX_3000_8)
            _rec("Axis5_BinarySpace", "BCE_LogitOffset_ValTuned", loff_te[:, best_i], extra=f"lam={PENALTY_GRID_8[best_i]}")
        else:
            [loff_te] = _fit_logit_offset_dev(x_fit, y_fit, logit_p_fit, [x_te], [logit_p_te], (DEFAULT_RIDGE_ALPHA,), dev)
            _rec("Axis5_BinarySpace", "BCE_LogitOffset_Fixed", loff_te[:, 0])

    _rec("Axis6_PenaltyPolicy", "Penalty_Fixed_3000", gric_te)
    sel_gl = _gcv_and_loocv_select_dev(x_fit, r_is_fit, x_te, ALPHAS_16, dev)
    _rec("Axis6_PenaltyPolicy", "Penalty_GCV", p_te + sel_gl["pred_gcv"], extra=f"lam={sel_gl['alpha_gcv']:.1f}")
    _rec("Axis6_PenaltyPolicy", "Penalty_LOOCV", p_te + sel_gl["pred_loocv"], extra=f"lam={sel_gl['alpha_loocv']:.1f}")

    for ai, al in enumerate(ALPHAS_16):
        ev_t = _eval_pred(y_te, gric_te_mat[:, ai], metric, task)
        ev_v = (
            _eval_pred(y_va, gric_va_mat[:, ai], metric, task)
            if (has_val and y_va is not None and gric_va_mat is not None)
            else {"loss": float("nan"), "aligned": float("nan")}
        )
        pen_rows.append(
            {
                "anchor": anchor,
                "dataset": ds,
                "task": task,
                "metric": metric,
                "seed": seed,
                "alpha": float(al),
                "test_loss": ev_t["loss"],
                "test_official": ev_t["official"],
                "test_aligned": ev_t["aligned"],
                "val_loss": ev_v["loss"],
                "val_aligned": ev_v["aligned"],
            }
        )

    if has_val and y_va is not None and gric_va_mat is not None:
        best_full = _select_min_idx(_eval_loss_vec(y_va, gric_va_mat, is_clf), tie_pref=IDX_3000_16)
        _rec("Axis6_PenaltyPolicy", "Penalty_ValTuned_Full", gric_te_mat[:, best_full], extra=f"lam={ALPHAS_16[best_full]:.1f}")
        rng_v16 = np.random.default_rng(20261207 + 1000 * seed + 37 * 16 + (abs(sum(ord(c) for c in ds)) % 997))
        l_te_vec = _eval_loss_vec(y_te, gric_te_mat, is_clf)
        o_te_vec = _eval_off_vec(y_te, gric_te_mat, is_clf, metric)
        d_l, d_o = [], []
        for _ in range(M_DRAWS):
            sub = _sample_val_indices_loss(rng_v16, len(y_va), y_va, 16, is_clf)
            ls = _eval_loss_vec(y_va[sub], gric_va_mat[sub], is_clf)
            bk = _select_min_idx(ls, tie_pref=IDX_3000_16)
            d_l.append(float(l_te_vec[bk]))
            d_o.append(float(o_te_vec[bk]))
        rows.append(
            {
                "anchor": anchor,
                "dataset": ds,
                "task": task,
                "metric": metric,
                "seed": seed,
                "n_fit": int(fit_mask.sum()),
                "axis": "Axis6_PenaltyPolicy",
                "method": "Penalty_ValTuned_n16_Mean",
                "extra": "M=50_draws",
                "official": float(np.mean(d_o)),
                "aligned": float(aligned(float(np.mean(d_o)), metric)),
                "loss": float(np.mean(d_l)),
                "brier": float(np.mean(d_l)) if is_clf else float("nan"),
                "nll": float("nan"),
                "ece": float("nan"),
                "mae": float(np.mean(d_l)) if not is_clf else float("nan"),
                "mse": float("nan"),
            }
        )

    if (
        run_nonlinear_suite
        and has_val
        and y_va is not None
        and krr_va_mat is not None
        and krr_te_mat is not None
        and lgb_va_mat is not None
        and lgb_te_mat is not None
        and gric_va_mat is not None
        and ry_va_mat is not None
    ):
        mask_15 = np.isin(ALPHAS_16, ALPHAS_15)
        gric_va_15 = gric_va_mat[:, mask_15]
        gric_te_15 = gric_te_mat[:, mask_15]
        feat_fix_te = ry_te_mat[:, IDX_3000_16]
        gric_fix_te = gric_te_mat[:, IDX_3000_16]

        models_vr: dict[str, tuple[np.ndarray, np.ndarray, int]] = {
            "Feat_Ridge_Fixed": (ry_va_mat[:, IDX_3000_16 : IDX_3000_16 + 1], feat_fix_te[:, None], 0),
            "GRiC_Fixed": (gric_va_15[:, IDX_3000_15 : IDX_3000_15 + 1], gric_fix_te[:, None], 0),
            "GRiC_Tuned": (gric_va_15, gric_te_15, IDX_3000_15),
            "KRR_Res_IS_Fixed": (krr_va_mat[:, IDX_KRR_DEF : IDX_KRR_DEF + 1], krr_te_mat[:, IDX_KRR_DEF : IDX_KRR_DEF + 1], 0),
            "KRR_Res_IS_Tuned": (krr_va_mat, krr_te_mat, IDX_KRR_DEF),
            "LGBM_Res_IS_Default": (lgb_va_mat[:, IDX_LGBM_GRID_DEF : IDX_LGBM_GRID_DEF + 1], lgb_def_te[:, None], 0),
            "LGBM_Res_IS_GridFixed": (lgb_va_mat[:, IDX_LGBM_GRID_DEF : IDX_LGBM_GRID_DEF + 1], lgb_te_mat[:, IDX_LGBM_GRID_DEF : IDX_LGBM_GRID_DEF + 1], 0),
            "LGBM_Res_IS_Tuned": (lgb_va_mat, lgb_te_mat, IDX_LGBM_GRID_DEF),
        }
        pre_vr = {}
        for m_name, (vm, tm, tp) in models_vr.items():
            l_te = _eval_loss_vec(y_te, tm, is_clf)
            o_te = _eval_off_vec(y_te, tm, is_clf, metric)
            pre_vr[m_name] = (vm, l_te, o_te, tp, tm.shape[1])

        b_list = [b for b in TDC_BUDGETS if b <= len(y_va)] + [len(y_va)]
        for sel_mode in ("val_loss", "official_metric"):
            for bi, budget in enumerate(b_list):
                b_lbl = "full" if (bi == len(b_list) - 1) else str(budget)
                n_rep = 1 if b_lbl == "full" else M_DRAWS
                if sel_mode == "val_loss":
                    rng_b = np.random.default_rng(20261207 + 1000 * seed + 37 * budget + (abs(sum(ord(c) for c in ds)) % 997))
                    subs = [_sample_val_indices_loss(rng_b, len(y_va), y_va, budget, is_clf) for _ in range(n_rep)]
                else:
                    nv_arg = 999999 if b_lbl == "full" else budget
                    subs = _sample_val_subsets_off(y_va, is_clf, nv_arg, n_rep, 70_000 + seed * 97 + nv_arg)

                for m_name, (vm, l_te, o_te, tp, n_k) in pre_vr.items():
                    if n_k == 1:
                        l_draws = np.array([float(l_te[0])])
                        o_draws = np.array([float(o_te[0])])
                    else:
                        d_l, d_o = [], []
                        for sub in subs:
                            if sel_mode == "val_loss":
                                ls = _eval_loss_vec(y_va[sub], vm[sub], is_clf)
                                bk = _select_min_idx(ls, tie_pref=tp)
                            else:
                                scs = _score_rows_vec(y_va[sub], vm[sub].T, metric, is_clf)
                                bk = int(np.argmin(scs)) if metric == "mae" else int(np.argmax(scs))
                            d_l.append(float(l_te[bk]))
                            d_o.append(float(o_te[bk]))
                        l_draws = np.asarray(d_l, dtype=np.float64)
                        o_draws = np.asarray(d_o, dtype=np.float64)

                    vr_rows.append(
                        {
                            "anchor": anchor,
                            "sel_mode": sel_mode,
                            "dataset": ds,
                            "task": task,
                            "metric": metric,
                            "seed": seed,
                            "n_tr": int(fit_mask.sum()),
                            "budget": b_lbl,
                            "model": m_name,
                            "K_candidates": n_k,
                            "off_mean": float(np.mean(o_draws)),
                            "off_sd_draws": float(np.std(o_draws, ddof=1)) if len(o_draws) > 1 else 0.0,
                            "loss_mean": float(np.mean(l_draws)),
                            "loss_p90": float(np.percentile(l_draws, 90.0)),
                        }
                    )

    return rows, pen_rows, vr_rows


def _process_one_ablation_dataset(
    ds: str,
    matched_dir: Path,
    canon_cache_dir: Path,
    shard_dir: Path,
    dev: torch.device,
    use_cache: bool = True,
) -> tuple[list[dict], list[dict], list[dict]]:
    import torch

    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shard_dir / f"{ds}.pkl"
    if use_cache and shard_path.is_file():
        with open(shard_path, "rb") as f:
            cached = pickle.load(f)
        print(f"[SKIP] {ds:32s} loaded from shard (rows={len(cached['rows'])})", flush=True)
        return cached["rows"], cached["pen_rows"], cached["vr_rows"]

    t0 = time.perf_counter()
    metric, task = metric_and_task(ds)
    all_rows: list[dict] = []
    all_pen_rows: list[dict] = []
    all_vr_rows: list[dict] = []

    sp0 = load_split(ds, 0)
    y0 = load_labels(ds, sp0).astype(np.float64)
    rf0, groups0, _ = load_features("all", ds, sp0)
    key_to_idx0 = {
        (str(s_v), int(r_v)): i_v for i_v, (s_v, r_v) in enumerate(zip(sp0["source"].to_numpy(), sp0["source_row_id"].to_numpy()))
    }

    for seed1 in range(1, 6):
        sp = load_split(ds, seed1)
        same_order1 = (
            np.array_equal(sp["source"].to_numpy(), sp0["source"].to_numpy())
            and np.array_equal(sp["source_row_id"].to_numpy(), sp0["source_row_id"].to_numpy())
        )
        if same_order1:
            y_all, rf = y0, rf0
        else:
            perm_idx1 = np.array(
                [key_to_idx0[(str(s_v), int(r_v))] for s_v, r_v in zip(sp["source"].to_numpy(), sp["source_row_id"].to_numpy())],
                dtype=np.int64,
            )
            y_all, rf = y0[perm_idx1], rf0[perm_idx1]
        fit_mask = (sp["split"] != "test").to_numpy()
        te_mask = (sp["split"] == "test").to_numpy()
        m_std = _fast_preprocess_manual_dev(rf, fit_mask, dev)

        cand = matched_dir / f"{ds}/seed_{seed1:03d}/gnn_trainval.npz"
        if cand.exists() or (matched_dir / f"{ds}/seed_{seed1:03d}/gnn_trainval.npz.gz").exists():
            npz_path = resolve_cache_path(matched_dir, Path(f"{ds}/seed_{seed1:03d}/gnn_trainval.npz"))
            h_raw, oof_raw, p_raw = load_aligned_gcn_cache(npz_path, sp, y_all, fit_mask)
        else:
            h_raw, oof_raw, p_raw = load_gnn_cache("gcn_tv_archived", ds, seed1, sp, require_oof=True, fit_on="trainval")

        r1, p1, v1 = _evaluate_anchor_split(
            anchor="GCN20_TrainVal",
            ds=ds,
            seed=seed1,
            task=task,
            metric=metric,
            y_all=y_all,
            fit_mask=fit_mask,
            va_mask=None,
            te_mask=te_mask,
            m_std=m_std,
            groups=groups0,
            p_raw=p_raw,
            oof_raw=oof_raw,
            h_raw=h_raw,
            run_feature_subsets=True,
            run_nonlinear_suite=False,
            run_val_selection_ablations=False,
            dev=dev,
        )
        all_rows.extend(r1)
        all_pen_rows.extend(p1)
        all_vr_rows.extend(v1)

    for seed0 in range(5):
        sp = load_split(ds, seed0)
        same_order = (
            np.array_equal(sp["source"].to_numpy(), sp0["source"].to_numpy())
            and np.array_equal(sp["source_row_id"].to_numpy(), sp0["source_row_id"].to_numpy())
        )
        if same_order:
            y_all, rf = y0, rf0
        else:
            perm_idx = np.array(
                [key_to_idx0[(str(s_v), int(r_v))] for s_v, r_v in zip(sp["source"].to_numpy(), sp["source_row_id"].to_numpy())],
                dtype=np.int64,
            )
            y_all, rf = y0[perm_idx], rf0[perm_idx]

        tr_mask = (sp["split"] == "train").to_numpy()
        va_mask = (sp["split"] == "valid").to_numpy()
        te_mask = (sp["split"] == "test").to_numpy()
        tv_mask = tr_mask | va_mask

        m_tr = _fast_preprocess_manual_dev(rf, tr_mask, dev)
        m_tv = _fast_preprocess_manual_dev(rf, tv_mask, dev)

        h_g20, oof_g20, p_g20 = load_gnn_cache("gcn", ds, seed0, sp, require_oof=True, fit_on="train")
        r2, p2, v2 = _evaluate_anchor_split(
            anchor="GCN20_TrainOnly",
            ds=ds,
            seed=seed0,
            task=task,
            metric=metric,
            y_all=y_all,
            fit_mask=tr_mask,
            va_mask=va_mask,
            te_mask=te_mask,
            m_std=m_tr,
            groups=groups0,
            p_raw=p_g20,
            oof_raw=oof_g20,
            h_raw=h_g20,
            run_feature_subsets=False,
            run_nonlinear_suite=False,
            run_val_selection_ablations=True,
            dev=dev,
            val_tuning_only=True,
        )
        all_rows.extend(r2)
        all_pen_rows.extend(p2)
        all_vr_rows.extend(v2)

        with np.load(canon_cache_dir / f"{ds}_seed{seed0:03d}.npz", allow_pickle=False) as z:
            p_ves = z["pred_val_es"].astype(np.float64)
            p_ces = z["pred_clean_es"].astype(np.float64)
            h_ces = z["h_clean_es"].astype(np.float64)

        r3, p3, v3 = _evaluate_anchor_split(
            anchor="CanonicalGCN_CleanES_TrainOnly",
            ds=ds,
            seed=seed0,
            task=task,
            metric=metric,
            y_all=y_all,
            fit_mask=tr_mask,
            va_mask=va_mask,
            te_mask=te_mask,
            m_std=m_tr,
            groups=groups0,
            p_raw=p_ces,
            oof_raw=None,
            h_raw=h_ces,
            run_feature_subsets=True,
            run_nonlinear_suite=True,
            run_val_selection_ablations=True,
            dev=dev,
        )
        all_rows.extend(r3)
        all_pen_rows.extend(p3)
        all_vr_rows.extend(v3)

        r4a, p4a, _ = _evaluate_anchor_split(
            anchor="CanonicalGCN_CleanES_FoldIn",
            ds=ds,
            seed=seed0,
            task=task,
            metric=metric,
            y_all=y_all,
            fit_mask=tv_mask,
            va_mask=None,
            te_mask=te_mask,
            m_std=m_tv,
            groups=groups0,
            p_raw=p_ces,
            oof_raw=None,
            h_raw=h_ces,
            run_feature_subsets=False,
            run_nonlinear_suite=False,
            run_val_selection_ablations=False,
            dev=dev,
            foldin_fast_only=True,
        )
        all_rows.extend(r4a)
        all_pen_rows.extend(p4a)

        r4b, p4b, _ = _evaluate_anchor_split(
            anchor="CanonicalGCN_ValES_FoldIn",
            ds=ds,
            seed=seed0,
            task=task,
            metric=metric,
            y_all=y_all,
            fit_mask=tv_mask,
            va_mask=None,
            te_mask=te_mask,
            m_std=m_tv,
            groups=groups0,
            p_raw=p_ves,
            oof_raw=None,
            h_raw=None,
            run_feature_subsets=False,
            run_nonlinear_suite=False,
            run_val_selection_ablations=False,
            dev=dev,
            foldin_fast_only=True,
        )
        all_rows.extend(r4b)
        all_pen_rows.extend(p4b)

    del rf0, y0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tmp_path = shard_path.with_suffix(".pkl.tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump({"rows": all_rows, "pen_rows": all_pen_rows, "vr_rows": all_vr_rows}, f)
    tmp_path.replace(shard_path)
    elapsed = time.perf_counter() - t0
    print(f"[DONE] {ds:32s} in {elapsed:5.1f}s | rows={len(all_rows)} vr={len(all_vr_rows)}", flush=True)
    return all_rows, all_pen_rows, all_vr_rows


def _compute_symmetric_lodo(pen_df: pd.DataFrame) -> pd.DataFrame:
    lodo_rows: list[dict] = []
    for anchor, sub in pen_df.groupby("anchor"):
        if not sub["val_loss"].notna().all():
            continue
        ds_curve = sub.groupby(["dataset", "alpha"], as_index=False)["val_loss"].mean()
        min_by_ds = ds_curve.groupby("dataset")["val_loss"].transform("min").clip(lower=1e-12)
        ds_curve["rel_exc"] = (ds_curve["val_loss"] - min_by_ds) / min_by_ds
        piv = ds_curve.pivot(index="dataset", columns="alpha", values="rel_exc")
        for ds in piv.index:
            holdout = piv.drop(ds)
            chosen_alpha = float(holdout.mean(axis=0).idxmin())
            ds_sub = sub[(sub["dataset"] == ds) & (np.isclose(sub["alpha"], chosen_alpha))]
            for _, r in ds_sub.iterrows():
                lodo_rows.append(
                    {
                        "anchor": anchor,
                        "dataset": ds,
                        "task": r["task"],
                        "metric": r["metric"],
                        "seed": int(r["seed"]),
                        "n_fit": int(sub[sub["dataset"] == ds].shape[0] // len(ALPHAS_16)),
                        "axis": "Axis6_PenaltyPolicy",
                        "method": "Penalty_LODO",
                        "extra": f"lam={chosen_alpha:.1f}",
                        "official": float(r["test_official"]),
                        "aligned": float(r["test_aligned"]),
                        "loss": float(r["test_loss"]),
                        "brier": float(r["test_loss"]) if r["task"] == "classification" else float("nan"),
                        "nll": float("nan"),
                        "ece": float("nan"),
                        "mae": float(r["test_loss"]) if r["task"] == "regression" else float("nan"),
                        "mse": float("nan"),
                    }
                )
    return pd.DataFrame(lodo_rows)


def _summarize_is_ablation_axes(ep_df: pd.DataFrame) -> pd.DataFrame:
    base_gric = ep_df[ep_df["method"] == "GRiC_Ridge_Fixed"][
        ["anchor", "dataset", "official", "aligned", "loss", "brier", "nll", "ece", "mae"]
    ].rename(columns={c: f"gric_{c}" for c in ("official", "aligned", "loss", "brier", "nll", "ece", "mae")})
    merged = ep_df.merge(base_gric, on=["anchor", "dataset"], how="left")
    merged["delta_aligned_vs_gric"] = merged["aligned"] - merged["gric_aligned"]
    merged["pct_loss_vs_gric"] = 100.0 * (merged["loss"] - merged["gric_loss"]) / np.maximum(merged["gric_loss"], 1e-12)

    summary_rows: list[dict] = []
    for (anchor, axis, method), sub in merged.groupby(["anchor", "axis", "method"]):
        n_ep = len(sub)
        clf_sub = sub[sub["task"] == "classification"]
        reg_sub = sub[sub["task"] == "regression"]
        cand_wins = int((sub["delta_aligned_vs_gric"] > 1e-12).sum())
        gric_wins = int((sub["delta_aligned_vs_gric"] < -1e-12).sum())
        summary_rows.append(
            {
                "anchor": anchor,
                "axis": axis,
                "method": method,
                "n_endpoints": n_ep,
                "cand_wins_vs_gric": cand_wins,
                "gric_wins_vs_cand": gric_wins,
                "ties": n_ep - cand_wins - gric_wins,
                "mean_delta_aligned_vs_gric": float(sub["delta_aligned_vs_gric"].mean()),
                "med_delta_aligned_vs_gric": float(sub["delta_aligned_vs_gric"].median()),
                "mean_pct_loss_excess": float(sub["pct_loss_vs_gric"].mean()),
                "med_pct_loss_excess": float(sub["pct_loss_vs_gric"].median()),
                "clf_mean_brier": float(clf_sub["brier"].mean()) if len(clf_sub) else float("nan"),
                "clf_mean_ece": float(clf_sub["ece"].mean()) if len(clf_sub) else float("nan"),
                "clf_mean_nll": float(clf_sub["nll"].mean()) if len(clf_sub) else float("nan"),
                "reg_mean_mae": float(reg_sub["mae"].mean()) if len(reg_sub) else float("nan"),
                "sm8_mean": float(sub[sub["dataset"].isin(SM8)]["official"].mean()) if len(sub[sub["dataset"].isin(SM8)]) == 8 else float("nan"),
                "lg5_mean": float(sub[sub["dataset"].isin(LG5)]["official"].mean()) if len(sub[sub["dataset"].isin(LG5)]) == 5 else float("nan"),
                "sp4_mean": float(sub[sub["dataset"].isin(SP4)]["official"].mean()) if len(sub[sub["dataset"].isin(SP4)]) == 4 else float("nan"),
            }
        )
    return pd.DataFrame(summary_rows)


def run_is_ablations_cli(args: argparse.Namespace) -> int:
    import torch

    t_start = time.perf_counter()
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = args.output_dir / "shards"
    datasets = parse_datasets(args.datasets)

    all_rows: list[dict] = []
    all_pen_rows: list[dict] = []
    all_vr_rows: list[dict] = []
    for ds in datasets:
        r, p, v = _process_one_ablation_dataset(
            ds,
            args.matched_dir,
            args.canonical_cache_dir,
            shard_dir,
            dev,
            use_cache=not args.no_cache,
        )
        all_rows.extend(r)
        all_pen_rows.extend(p)
        all_vr_rows.extend(v)

    if args.datasets != "all":
        print(f"Completed IS ablation shard(s) ({len(datasets)} datasets) in {time.perf_counter() - t_start:.1f}s", flush=True)
        return 0

    pen_df = pd.DataFrame(all_pen_rows)
    lodo_df = _compute_symmetric_lodo(pen_df)
    splits_df = pd.concat([pd.DataFrame(all_rows), lodo_df], ignore_index=True)
    splits_df.to_csv(args.output_dir / "is_ablation_all_splits.csv", index=False)

    ep_df = splits_df.groupby(["anchor", "dataset", "task", "metric", "axis", "method"], as_index=False)[
        ["n_fit", "official", "aligned", "loss", "brier", "nll", "ece", "mae", "mse"]
    ].mean()
    ep_df.to_csv(args.output_dir / "is_ablation_endpoint_means.csv", index=False)

    vr_df = pd.DataFrame(all_vr_rows)
    vr_df.to_csv(args.output_dir / "canonical_gcn_nonlinear_val_regimes.csv", index=False)

    sum_df = _summarize_is_ablation_axes(ep_df)
    sum_df.to_csv(args.output_dir / "is_ablation_axis_summary.csv", index=False)
    print(f"Saved IS ablation CSVs -> {args.output_dir} in {time.perf_counter() - t_start:.1f}s", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: val-regimes
# ---------------------------------------------------------------------------


def _fit_ridge_multi_8(x_tr: np.ndarray, y_mat: np.ndarray, x_ev: np.ndarray, dev: torch.device) -> np.ndarray:
    import torch

    with torch.no_grad():
        xt = torch.as_tensor(x_tr, dtype=torch.float64, device=dev)
        yt = torch.as_tensor(y_mat, dtype=torch.float64, device=dev)
        xe = torch.as_tensor(x_ev, dtype=torch.float64, device=dev)
        mu = xt.mean(dim=0)
        xc = xt - mu
        xec = xe - mu
        ym = yt.mean(dim=0)
        yc = yt - ym.unsqueeze(0)
        preds_list = []
        if xc.shape[0] < xc.shape[1]:
            gram = xc @ xc.T
            gram_te = xec @ xc.T
            for al in PENALTY_GRID_8:
                buf = gram.clone()
                buf.diagonal().add_(float(al))
                chol = torch.linalg.cholesky(buf)
                dual = torch.cholesky_solve(yc, chol)
                preds_list.append((gram_te @ dual) + ym.unsqueeze(0))
        else:
            cov = xc.T @ xc
            rhs = xc.T @ yc
            for al in PENALTY_GRID_8:
                buf = cov.clone()
                buf.diagonal().add_(float(al))
                chol = torch.linalg.cholesky(buf)
                w = torch.cholesky_solve(rhs, chol)
                preds_list.append((xec @ w) + ym.unsqueeze(0))
        res = torch.stack(preds_list, dim=-1).cpu().numpy()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def _fit_krr_42(x_tr: np.ndarray, y_mat: np.ndarray, x_ev: np.ndarray, dev: torch.device) -> np.ndarray:
    import torch

    with torch.no_grad():
        xt = torch.as_tensor(x_tr, dtype=torch.float64, device=dev)
        yt = torch.as_tensor(y_mat, dtype=torch.float64, device=dev)
        xe = torch.as_tensor(x_ev, dtype=torch.float64, device=dev)
        ym = yt.mean(dim=0)
        yc = yt - ym.unsqueeze(0)
        d_act = max(float((xt.std(dim=0, correction=0) > 1e-8).sum().item()), 1.0)
        tr_sq = (xt * xt).sum(dim=1, keepdim=True)
        ev_sq = (xe * xe).sum(dim=1, keepdim=True)
        d_tr = torch.clamp(tr_sq + tr_sq.T - 2.0 * (xt @ xt.T), min=0.0)
        d_ev = torch.clamp(ev_sq + tr_sq.T - 2.0 * (xe @ xt.T), min=0.0)
        out_list = []
        for gm in KRR_GAMMA_MULTS:
            g_val = gm / d_act
            k_tr = torch.exp(-g_val * d_tr)
            k_ev = torch.exp(-g_val * d_ev)
            for al in KRR_ALPHAS:
                buf = k_tr.clone()
                buf.diagonal().add_(float(al))
                chol = torch.linalg.cholesky(buf)
                dual = torch.cholesky_solve(yc, chol)
                out_list.append(((k_ev @ dual) + ym.unsqueeze(0)).cpu().numpy())
            del k_tr, k_ev
        del xt, yt, xe, d_tr, d_ev
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.stack(out_list, axis=-1)


def _fit_logistic_grid(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray) -> np.ndarray:
    out = np.empty((len(x_ev), len(PENALTY_GRID_8)), dtype=np.float64)
    clf = LogisticRegression(penalty="l2", solver="lbfgs", max_iter=300, warm_start=True)
    for j in reversed(range(len(PENALTY_GRID_8))):
        clf.set_params(C=1.0 / PENALTY_GRID_8[j])
        clf.fit(x_tr, y_tr.astype(int))
        out[:, j] = _clip_prob(clf.predict_proba(x_ev)[:, 1])
    return out


def _evaluate_val_regime_draws(
    panel: str,
    ds: str,
    task: str,
    metric: str,
    seed: int,
    n_tr: int,
    n_va: int,
    y_va: np.ndarray,
    y_te: np.ndarray,
    is_clf: bool,
    budgets: list[int],
    gric_te_loss: float,
    gric_te_off: float,
    model_bank: dict[str, tuple[np.ndarray, np.ndarray, int, str]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    pre = {}
    for m_name, (va_mat, te_mat, tie_pref, cat) in model_bank.items():
        if va_mat.ndim == 1:
            va_mat = va_mat[:, None]
            te_mat = te_mat[:, None]
        l_va_full = _eval_loss_vec(y_va, va_mat, is_clf)
        l_te_vec = _eval_loss_vec(y_te, te_mat, is_clf)
        o_te_vec = _eval_off_vec(y_te, te_mat, is_clf, metric)
        k_star = int(np.argmin(l_te_vec))
        pre[m_name] = (va_mat, l_va_full, l_te_vec, o_te_vec, k_star, tie_pref, cat, va_mat.shape[1])

    b_list = [b for b in budgets if b <= n_va] + [n_va]
    for b_i, budget in enumerate(b_list):
        b_lbl = "full" if (b_i == len(b_list) - 1) else str(budget)
        n_rep = 1 if b_lbl == "full" else M_DRAWS
        rng = np.random.default_rng(20261207 + 1000 * seed + 37 * budget + (abs(sum(ord(c) for c in ds)) % 997))
        subs = [_sample_val_indices_loss(rng, n_va, y_va, budget, is_clf) for _ in range(n_rep)]

        for m_name, (va_mat, l_va_full, l_te_vec, o_te_vec, k_star, tie_pref, cat, n_k) in pre.items():
            if n_k == 1:
                l_draws = np.repeat(l_te_vec[0], n_rep)
                o_draws = np.repeat(o_te_vec[0], n_rep)
                o_by_off_draws = o_draws
                slack_arr = np.zeros(n_rep)
                est_var_arr = np.zeros(n_rep)
                optimism_arr = np.zeros(n_rep)
                shift_arr = np.zeros(n_rep)
            else:
                sel_k = np.empty(n_rep, dtype=np.int64)
                sel_k_off = np.empty(n_rep, dtype=np.int64)
                slack_arr = np.empty(n_rep, dtype=np.float64)
                est_var_arr = np.empty(n_rep, dtype=np.float64)
                optimism_arr = np.empty(n_rep, dtype=np.float64)
                shift_arr = np.empty(n_rep, dtype=np.float64)
                compute_off_sel = (
                    metric != "mae"
                    and b_lbl in ("16", "32", "full")
                    and m_name in ("GRiC_Tuned", "Feat_Ridge_Tuned", "Feat_TaskLoss_Tuned", "ValW_1D_Tuned", "KRR_Res_IS_Tuned", "LGBM_Res_IS_Tuned")
                )
                for r_i, sub in enumerate(subs):
                    yv_s = y_va[sub]
                    lv_sub = _eval_loss_vec(yv_s, va_mat[sub], is_clf)
                    kh = _select_min_idx(lv_sub, tie_pref=tie_pref)
                    sel_k[r_i] = kh
                    if compute_off_sel:
                        ov_sub = _eval_off_vec(yv_s, va_mat[sub], is_clf, metric)
                        sel_k_off[r_i] = _select_min_idx(-ov_sub, tie_pref=tie_pref)
                    else:
                        sel_k_off[r_i] = kh

                    slack_arr[r_i] = float(lv_sub[kh] - lv_sub[k_star])
                    est_var_arr[r_i] = float(lv_sub[k_star] - l_va_full[k_star])
                    optimism_arr[r_i] = float(l_va_full[kh] - lv_sub[kh])
                    shift_arr[r_i] = float(l_te_vec[kh] - l_va_full[kh]) - float(l_te_vec[k_star] - l_va_full[k_star])

                l_draws = l_te_vec[sel_k]
                o_draws = o_te_vec[sel_k]
                o_by_off_draws = o_te_vec[sel_k_off]

            denom = max(gric_te_loss, 1e-12)
            ex_vs_gric = 100.0 * (l_draws - gric_te_loss) / denom
            oracle_vs_gric = 100.0 * (float(l_te_vec[k_star]) - gric_te_loss) / denom
            regret_vs_oracle = 100.0 * (l_draws - float(l_te_vec[k_star])) / denom
            off_deltas = np.array([aligned(float(v) - gric_te_off, metric) for v in o_draws], dtype=np.float64)
            off_by_off_deltas = np.array([aligned(float(v) - gric_te_off, metric) for v in o_by_off_draws], dtype=np.float64)

            rows.append(
                {
                    "panel": panel,
                    "dataset": ds,
                    "task": task,
                    "metric": metric,
                    "seed": seed,
                    "n_tr": n_tr,
                    "n_valid_total": n_va,
                    "budget": b_lbl,
                    "n_draws": n_rep,
                    "model": m_name,
                    "category": cat,
                    "K_candidates": n_k,
                    "loss_mean": float(np.mean(l_draws)),
                    "loss_sd": float(np.std(l_draws, ddof=1)) if n_rep > 1 else 0.0,
                    "loss_p10_best": float(np.percentile(l_draws, 10.0)),
                    "loss_p90_worst": float(np.percentile(l_draws, 90.0)),
                    "ex_vs_gric_mean_pct": float(np.mean(ex_vs_gric)),
                    "ex_vs_gric_p10_best_pct": float(np.percentile(ex_vs_gric, 10.0)),
                    "ex_vs_gric_p90_worst_pct": float(np.percentile(ex_vs_gric, 90.0)),
                    "oracle_vs_gric_pct": oracle_vs_gric,
                    "regret_vs_oracle_pct": float(np.mean(regret_vs_oracle)),
                    "dec_slack_pct": float(100.0 * np.mean(slack_arr) / denom),
                    "dec_est_var_pct": float(100.0 * np.mean(est_var_arr) / denom),
                    "dec_est_abs_pct": float(100.0 * np.mean(np.abs(est_var_arr)) / denom),
                    "dec_optimism_pct": float(100.0 * np.mean(optimism_arr) / denom),
                    "dec_shift_pct": float(100.0 * np.mean(shift_arr) / denom),
                    "off_mean": float(np.mean(o_draws)),
                    "off_sd": float(np.std(o_draws, ddof=1)) if n_rep > 1 else 0.0,
                    "off_vs_gric_mean": float(np.mean(off_deltas)),
                    "off_vs_gric_p10_worst": float(np.percentile(off_deltas, 10.0)),
                    "off_vs_gric_p90_best": float(np.percentile(off_deltas, 90.0)),
                    "surrogate_mismatch_off_delta": float(np.mean(off_by_off_deltas - off_deltas)),
                }
            )
    return rows


def _build_val_regime_bank(
    panel_name: str,
    ds: str,
    task: str,
    metric: str,
    seed: int,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    te_mask: np.ndarray,
    y_all: np.ndarray,
    m_std: np.ndarray,
    p_raw: np.ndarray,
    oof_raw: np.ndarray | None,
    h_raw: np.ndarray | None,
    epoch_preds_raw: list[np.ndarray] | None,
    shared_cache: dict[str, object],
    dev: torch.device,
    n_threads: int,
) -> list[dict[str, object]]:
    is_clf = task == "classification"
    ev_mask = va_mask | te_mask
    ev_idx = np.flatnonzero(ev_mask)
    va_in_ev = np.isin(ev_idx, np.flatnonzero(va_mask))
    te_in_ev = ~va_in_ev

    y_tr, y_va, y_te = y_all[tr_mask], y_all[va_mask], y_all[te_mask]
    p_all = _clip_prob(p_raw) if is_clf else p_raw.copy()
    p_tr = p_all[tr_mask]
    r_is_tr = y_tr - p_tr

    ry_ev = shared_cache["ry_ev"]
    krr_y_ev = shared_cache["krr_y_ev"]
    lgb_y_def = shared_cache["lgb_y_def"]
    lgb_y_grid = shared_cache["lgb_y_grid"]
    log_y_ev = shared_cache.get("log_y_ev")

    rp_ev = _fit_ridge_multi_8(m_std[tr_mask], p_tr[:, None], m_std[ev_mask], dev)[:, 0, :]
    gric_ev = p_all[ev_mask, None] + (ry_ev - rp_ev)

    yp_tr_3000 = _solve_ridge_dev(m_std[tr_mask], {"y": y_tr, "p": p_tr}, [m_std[tr_mask]], np.array([DEFAULT_RIDGE_ALPHA]), dev)
    p_c = p_tr - np.mean(p_tr)
    denom_fg = float(p_c @ (p_tr - yp_tr_3000["p"][0][:, 0]))
    gam_free = float((p_c @ (y_tr - yp_tr_3000["y"][0][:, 0])) / denom_fg) if abs(denom_fg) > 1e-12 else 1.0
    free_gam_ev = ry_ev[:, IDX_3000_8] + gam_free * (p_all[ev_mask] - rp_ev[:, IDX_3000_8])

    lbl_off_ev = p_all[ev_mask, None] + (ry_ev - float(np.mean(y_tr)))
    stk_is_in = np.hstack([m_std, p_all[:, None]])
    stk_is_ev = _fit_ridge_multi_8(stk_is_in[tr_mask], y_tr[:, None], stk_is_in[ev_mask], dev)[:, 0, :]

    vw_1d_ev = GAMMA_GRID[None, :] * p_all[ev_mask, None] + (1.0 - GAMMA_GRID[None, :]) * ry_ev[:, IDX_3000_8 : IDX_3000_8 + 1]
    vw_2d_list, res_2d_list = [], []
    for j in range(len(PENALTY_GRID_8)):
        p_perp_j = p_all[ev_mask] - rp_ev[:, j]
        vw_2d_list.append(GAMMA_GRID[None, :] * p_all[ev_mask, None] + (1.0 - GAMMA_GRID[None, :]) * ry_ev[:, j : j + 1])
        res_2d_list.append(ry_ev[:, j : j + 1] + GAMMA_GRID[None, :] * p_perp_j[:, None])
    vw_2d_ev = np.hstack(vw_2d_list)
    res_2d_ev = np.hstack(res_2d_list)

    r_targets = [r_is_tr]
    has_oof = oof_raw is not None and np.all(np.isfinite(oof_raw[tr_mask]))
    if has_oof:
        p_oof_tr = _clip_prob(oof_raw[tr_mask]) if is_clf else oof_raw[tr_mask].copy()
        r_targets.append(y_tr - p_oof_tr)
    krr_res_all = _fit_krr_42(m_std[tr_mask], np.column_stack(r_targets), m_std[ev_mask], dev)
    krr_is_ev = p_all[ev_mask, None] + krr_res_all[:, 0, :]

    lgb_ris_def, _, _, lgb_ris_grid = _fit_lgbm_suite(
        m_std[tr_mask], r_is_tr, None, m_std[ev_mask], seed, is_binary_label=False, full_grid=True, n_threads=n_threads
    )
    assert lgb_ris_grid is not None
    lgb_ris_def_ev = p_all[ev_mask] + lgb_ris_def
    lgb_ris_grid_ev = p_all[ev_mask, None] + lgb_ris_grid

    model_bank: dict[str, tuple[np.ndarray, np.ndarray, int, str]] = {}

    def _reg(name: str, ev_arr: np.ndarray, tie_pref: int, cat: str) -> None:
        model_bank[name] = (ev_arr[va_in_ev], ev_arr[te_in_ev], tie_pref, cat)

    _reg("GRiC_Fixed", gric_ev[:, IDX_3000_8], 0, "Fixed_Linear")
    _reg("GRiC_Tuned", gric_ev, IDX_3000_8, "Tuned_1D")
    _reg("Upstream_Fixed", p_all[ev_mask], 0, "Fixed_Single")
    _reg("Feat_Ridge_Fixed", ry_ev[:, IDX_3000_8], 0, "Fixed_Single")
    _reg("Feat_Ridge_Tuned", ry_ev, IDX_3000_8, "Tuned_1D")
    _reg("Feat_TaskLoss_Tuned", log_y_ev if (is_clf and log_y_ev is not None) else ry_ev, IDX_3000_8, "Tuned_1D")
    _reg("Equal_Avg_Fixed", 0.5 * p_all[ev_mask] + 0.5 * ry_ev[:, IDX_3000_8], 0, "Fixed_Linear")
    _reg("Equal_Avg_TunedFeat", 0.5 * p_all[ev_mask, None] + 0.5 * ry_ev, IDX_3000_8, "Tuned_1D")
    _reg("ValW_1D_Tuned", vw_1d_ev, IDX_G05, "Tuned_1D")
    _reg("ValW_2D_Tuned", vw_2d_ev, IDX_3000_8 * len(GAMMA_GRID) + IDX_G05, "Tuned_2D")
    _reg("Label_Offset_Fixed", lbl_off_ev[:, IDX_3000_8], 0, "Fixed_Linear")
    _reg("Label_Offset_Tuned", lbl_off_ev, IDX_3000_8, "Tuned_1D")
    _reg("Free_Gamma_FixedLam", free_gam_ev, 0, "Fixed_Linear")
    _reg("Res_2D_Tuned", res_2d_ev, IDX_3000_8 * len(GAMMA_GRID) + IDX_G10, "Tuned_2D")
    _reg("Stacking_IS_Fixed", stk_is_ev[:, IDX_3000_8], 0, "Fixed_Linear")
    _reg("Stacking_IS_Tuned", stk_is_ev, IDX_3000_8, "Tuned_1D")
    _reg("KRR_Res_IS_Fixed", krr_is_ev[:, IDX_KRR_DEF], 0, "Fixed_Nonlinear")
    _reg("KRR_Res_IS_Tuned", krr_is_ev, IDX_KRR_DEF, "Tuned_Nonlinear")
    _reg("KRR_Feat_Fixed", krr_y_ev[:, IDX_KRR_DEF], 0, "Fixed_Nonlinear")
    _reg("KRR_Feat_Tuned", krr_y_ev, IDX_KRR_DEF, "Tuned_Nonlinear")
    _reg("LGBM_Res_IS_Default", lgb_ris_def_ev, 0, "Fixed_Nonlinear")
    _reg("LGBM_Res_IS_Tuned", lgb_ris_grid_ev, 19, "Tuned_Nonlinear")
    _reg("LGBM_Feat_Default", lgb_y_def, 0, "Fixed_Nonlinear")
    _reg("LGBM_Feat_Tuned", lgb_y_grid, 19, "Tuned_Nonlinear")

    if has_oof:
        p_oof_full = np.where(tr_mask, oof_raw, p_raw)
        if is_clf:
            p_oof_full = _clip_prob(p_oof_full)
        stk_oof_in = stacking_input(m_std, p_oof_full, p_all, tr_mask).astype(np.float64)
        stk_oof_ev = _fit_ridge_multi_8(stk_oof_in[tr_mask], y_tr[:, None], stk_oof_in[ev_mask], dev)[:, 0, :]
        _reg("Stacking_OOF_Fixed", stk_oof_ev[:, IDX_3000_8], 0, "Fixed_Linear")
        _reg("Stacking_OOF_Tuned", stk_oof_ev, IDX_3000_8, "Tuned_1D")
        krr_oof_ev = p_all[ev_mask, None] + krr_res_all[:, 1, :]
        _reg("KRR_Res_OOF_Fixed", krr_oof_ev[:, IDX_KRR_DEF], 0, "Fixed_Nonlinear")
        _reg("KRR_Res_OOF_Tuned", krr_oof_ev, IDX_KRR_DEF, "Tuned_Nonlinear")

        if panel_name == "TDC_GCN20":
            lgb_roof_def, _, _, lgb_roof_grid = _fit_lgbm_suite(
                m_std[tr_mask], r_targets[1], None, m_std[ev_mask], seed, is_binary_label=False, full_grid=True, n_threads=n_threads
            )
            assert lgb_roof_grid is not None
            _reg("LGBM_Res_OOF_Default", p_all[ev_mask] + lgb_roof_def, 0, "Fixed_Nonlinear")
            _reg("LGBM_Res_OOF_Tuned", p_all[ev_mask, None] + lgb_roof_grid, 19, "Tuned_Nonlinear")

            lgb_stk_def, _, _, lgb_stk_grid = _fit_lgbm_suite(
                stk_oof_in[tr_mask], y_tr, None, stk_oof_in[ev_mask], seed, is_binary_label=is_clf, full_grid=True, n_threads=n_threads
            )
            assert lgb_stk_grid is not None
            _reg("LGBM_Stacking_OOF_Default", lgb_stk_def, 0, "Fixed_Nonlinear")
            _reg("LGBM_Stacking_OOF_Tuned", lgb_stk_grid, 19, "Tuned_Nonlinear")

    if h_raw is not None:
        h_std = preprocess_encoder(h_raw, tr_mask).astype(np.float64)
        hm_std = np.hstack([h_std, m_std])
        cat_ev = _fit_ridge_multi_8(hm_std[tr_mask], y_tr[:, None], hm_std[ev_mask], dev)[:, 0, :]
        jres_ev = p_all[ev_mask, None] + _fit_ridge_multi_8(hm_std[tr_mask], r_is_tr[:, None], hm_std[ev_mask], dev)[:, 0, :]
        _reg("Concat_Ridge_Fixed", cat_ev[:, IDX_3000_8], 0, "Fixed_Whitebox")
        _reg("Concat_Ridge_Tuned", cat_ev, IDX_3000_8, "Tuned_Whitebox")
        _reg("Joint_Emb_Res_Fixed", jres_ev[:, IDX_3000_8], 0, "Fixed_Whitebox")
        _reg("Joint_Emb_Res_Tuned", jres_ev, IDX_3000_8, "Tuned_Whitebox")
        if is_clf:
            _reg("Concat_TaskLoss_Tuned", _fit_logistic_grid(hm_std[tr_mask], y_tr, hm_std[ev_mask]), IDX_3000_8, "Tuned_Whitebox")
        else:
            _reg("Concat_TaskLoss_Tuned", cat_ev, IDX_3000_8, "Tuned_Whitebox")

    if is_clf:
        logit_p_all = np.log(p_all / (1.0 - p_all))
        [loff_ev] = _fit_logit_offset_dev(m_std[tr_mask], y_tr, logit_p_all[tr_mask], [m_std[ev_mask]], [logit_p_all[ev_mask]], PENALTY_GRID_8, dev)
        _reg("Logit_Offset_Fixed", loff_ev[:, IDX_3000_8], 0, "Fixed_Linear")
        _reg("Logit_Offset_Tuned", loff_ev, IDX_3000_8, "Tuned_1D")

    if epoch_preds_raw is not None:
        ep_ev_list, gric_ep_list = [], []
        for p_ep_raw in epoch_preds_raw:
            p_ep = _clip_prob(p_ep_raw) if is_clf else p_ep_raw.copy()
            ep_ev_list.append(p_ep[ev_mask, None])
            rp_ep = _fit_ridge_multi_8(m_std[tr_mask], p_ep[tr_mask, None], m_std[ev_mask], dev)[:, 0, :]
            gric_ep_list.append(p_ep[ev_mask, None] + (ry_ev - rp_ep))
        tie_ep = 1 if "GCN" in panel_name else 4
        _reg("Upstream_Epoch_Tuned", np.hstack(ep_ev_list), tie_ep, "Tuned_Stage1")
        _reg("GRiC_Epoch_Lam_Tuned", np.hstack(gric_ep_list), tie_ep * len(PENALTY_GRID_8) + IDX_3000_8, "Tuned_Stage1")

    gric_te_pred = gric_ev[te_in_ev, IDX_3000_8]
    gric_te_loss = float(_eval_loss_vec(y_te, gric_te_pred, is_clf)[0])
    gric_te_off = float(_eval_off_vec(y_te, gric_te_pred, is_clf, metric)[0])
    budgets = list(BIOGEN_BUDGETS) if "Biogen" in panel_name else list(TDC_BUDGETS)
    return _evaluate_val_regime_draws(
        panel_name, ds, task, metric, seed, int(tr_mask.sum()), int(va_mask.sum()), y_va, y_te, is_clf, budgets, gric_te_loss, gric_te_off, model_bank
    )


def _run_one_tdc_val_regime(task_args: tuple[str, str, tuple[int, ...]]) -> list[dict[str, object]]:
    import torch

    ds, dev_str, seeds = task_args
    t0 = time.time()
    dev = torch.device(dev_str if torch.cuda.is_available() or dev_str == "cpu" else "cpu")
    n_threads = 5
    metric, task = metric_and_task(ds)
    is_clf = task == "classification"

    sp0 = load_split(ds, seeds[0])
    y_base = load_labels(ds, sp0).astype(np.float64)
    raw_feat = load_features("all", ds, sp0)[0].astype(np.float64)
    key0 = {(str(s), int(ri)): i for i, (s, ri) in enumerate(zip(sp0["source"], sp0["source_row_id"]))}

    out_rows: list[dict[str, object]] = []
    for seed in seeds:
        sp = load_split(ds, seed)
        same_order = (
            np.array_equal(sp["source"].to_numpy(), sp0["source"].to_numpy())
            and np.array_equal(sp["source_row_id"].to_numpy(), sp0["source_row_id"].to_numpy())
        )
        if same_order:
            y_all, rf = y_base, raw_feat
        else:
            perm = [key0[(str(s), int(ri))] for s, ri in zip(sp["source"], sp["source_row_id"])]
            y_all, rf = y_base[perm], raw_feat[perm]

        tr_mask = (sp["split"] == "train").to_numpy()
        va_mask = (sp["split"] == "valid").to_numpy()
        te_mask = (sp["split"] == "test").to_numpy()
        ev_mask = va_mask | te_mask
        y_tr = y_all[tr_mask]

        m_std = _fast_preprocess_manual_dev(rf, tr_mask, dev)
        ry_ev = _fit_ridge_multi_8(m_std[tr_mask], y_tr[:, None], m_std[ev_mask], dev)[:, 0, :]
        krr_y_ev = _fit_krr_42(m_std[tr_mask], y_tr[:, None], m_std[ev_mask], dev)[:, 0, :]
        lgb_y_def, _, _, lgb_y_grid = _fit_lgbm_suite(
            m_std[tr_mask], y_tr, None, m_std[ev_mask], seed, is_binary_label=is_clf, full_grid=True, n_threads=n_threads
        )
        assert lgb_y_grid is not None
        log_y_ev = _fit_logistic_grid(m_std[tr_mask], y_tr, m_std[ev_mask]) if is_clf else None
        shared = {"ry_ev": ry_ev, "krr_y_ev": krr_y_ev, "lgb_y_def": lgb_y_def, "lgb_y_grid": lgb_y_grid, "log_y_ev": log_y_ev}

        h_gcn, oof_gcn, p_gcn = load_gnn_cache("gcn", ds, seed, sp, require_oof=True, fit_on="train")
        gcn_ep_preds = [load_gnn_cache(cv, ds, seed, sp, require_oof=False, fit_on="train")[2].astype(np.float64) for cv in ("gcn_ep10", "gcn", "gcn_ep30", "gcn_ep40", "gcn_ep50", "gcn_ep100")]
        out_rows.extend(_build_val_regime_bank("TDC_GCN20", ds, task, metric, seed, tr_mask, va_mask, te_mask, y_all, m_std, p_gcn.astype(np.float64), oof_gcn.astype(np.float64), h_gcn.astype(np.float64), gcn_ep_preds, shared, dev, n_threads))

        h_dm, oof_dm, p_dm = load_gnn_cache("dmpnn", ds, seed, sp, require_oof=True, fit_on="train")
        dm_ep_preds = [load_gnn_cache(cv, ds, seed, sp, require_oof=False, fit_on="train")[2].astype(np.float64) for cv in ("dmpnn_ep10", "dmpnn_ep20", "dmpnn_ep30", "dmpnn_ep40", "dmpnn", "dmpnn_ep100")]
        out_rows.extend(_build_val_regime_bank("TDC_DMPNN50", ds, task, metric, seed, tr_mask, va_mask, te_mask, y_all, m_std, p_dm.astype(np.float64), oof_dm.astype(np.float64), h_dm.astype(np.float64), dm_ep_preds, shared, dev, n_threads))

    print(f"  [{dev_str}] finished {ds:32s} in {time.time() - t0:.1f}s ({len(out_rows)} rows)", flush=True)
    return out_rows


def _run_biogen_chemberta_panel(grover_cells: Path, biogen_cb_dir: Path, dev_str: str) -> list[dict[str, object]]:
    import torch

    t0 = time.time()
    dev = torch.device(dev_str if torch.cuda.is_available() or dev_str == "cpu" else "cpu")
    entries = [e for e in json.loads(grover_cells.read_text())["entries"] if e["base"] == "grover_graph"]
    out_rows: list[dict[str, object]] = []
    for assay in ("HLM", "MDR1_ER", "Sol", "hPPB", "rPPB", "RLM"):
        e0 = [e for e in entries if e["assay"] == assay and int(e["seed"]) == 1][0]
        with np.load(e0["input"], allow_pickle=False) as z_in:
            x_raw = z_in["x"].astype(np.float64)
            y_all = z_in["y"].astype(np.float64)
        for seed in range(1, 6):
            e = [x for x in entries if x["assay"] == assay and int(x["seed"]) == seed][0]
            fit_idx = np.asarray(e["gradient_FR"], dtype=np.int64)
            val_idx = np.asarray(e["checkpoint_V"], dtype=np.int64)
            with np.load(biogen_cb_dir / f"{assay}_seed{seed:03d}.npz", allow_pickle=True) as zp:
                test_idx = zp["test_indices"].astype(np.int64)
                p_ep20 = np.zeros(len(y_all), dtype=np.float64)
                p_ep20[fit_idx] = zp["p_fit_ep20"].astype(np.float64)
                p_ep20[val_idx] = zp["p_val_ep20"].astype(np.float64)
                p_ep20[test_idx] = zp["p_test_ep20"].astype(np.float64)

            tr_mask = np.zeros(len(y_all), dtype=bool)
            va_mask = np.zeros(len(y_all), dtype=bool)
            te_mask = np.zeros(len(y_all), dtype=bool)
            tr_mask[fit_idx] = True
            va_mask[val_idx] = True
            te_mask[test_idx] = True
            ev_mask = va_mask | te_mask
            y_tr = y_all[tr_mask]

            m_std = _fast_preprocess_manual_dev(x_raw, tr_mask, dev)
            ry_ev = _fit_ridge_multi_8(m_std[tr_mask], y_tr[:, None], m_std[ev_mask], dev)[:, 0, :]
            krr_y_ev = _fit_krr_42(m_std[tr_mask], y_tr[:, None], m_std[ev_mask], dev)[:, 0, :]
            lgb_y_def, _, _, lgb_y_grid = _fit_lgbm_suite(m_std[tr_mask], y_tr, None, m_std[ev_mask], seed, is_binary_label=False, full_grid=True, n_threads=8)
            assert lgb_y_grid is not None
            shared = {"ry_ev": ry_ev, "krr_y_ev": krr_y_ev, "lgb_y_def": lgb_y_def, "lgb_y_grid": lgb_y_grid, "log_y_ev": None}
            out_rows.extend(_build_val_regime_bank("Biogen_CB20", assay, "regression", "mae", seed, tr_mask, va_mask, te_mask, y_all, m_std, p_ep20, None, None, None, shared, dev, 8))
    print(f"  [Biogen CB20] finished in {time.time() - t0:.1f}s ({len(out_rows)} rows)", flush=True)
    return out_rows


def _aggregate_val_regime_summaries(df_all: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    num_cols = [
        "loss_mean",
        "loss_sd",
        "loss_p10_best",
        "loss_p90_worst",
        "ex_vs_gric_mean_pct",
        "ex_vs_gric_p10_best_pct",
        "ex_vs_gric_p90_worst_pct",
        "oracle_vs_gric_pct",
        "regret_vs_oracle_pct",
        "dec_slack_pct",
        "dec_est_var_pct",
        "dec_est_abs_pct",
        "dec_optimism_pct",
        "dec_shift_pct",
        "off_mean",
        "off_sd",
        "off_vs_gric_mean",
        "off_vs_gric_p10_worst",
        "off_vs_gric_p90_best",
        "surrogate_mismatch_off_delta",
    ]
    ep_df = df_all.groupby(["panel", "dataset", "task", "metric", "budget", "model", "category", "K_candidates"], as_index=False).agg(
        n_tr_mean=("n_tr", "mean"),
        n_valid_min=("n_valid_total", "min"),
        **{c: (c, "mean") for c in num_cols},
    )
    cohorts = [
        ("TDC_GCN20_All22", (ep_df["panel"] == "TDC_GCN20") & (ep_df["budget"].isin(["16", "32", "full"]))),
        ("TDC_GCN20_Large6", (ep_df["panel"] == "TDC_GCN20") & (ep_df["n_valid_min"] >= 728)),
        ("TDC_GCN20_Small13", (ep_df["panel"] == "TDC_GCN20") & (ep_df["n_tr_mean"] < 800) & (ep_df["budget"].isin(["16", "32", "full"]))),
        ("TDC_DMPNN50_All22", (ep_df["panel"] == "TDC_DMPNN50") & (ep_df["budget"].isin(["16", "32", "full"]))),
        ("TDC_DMPNN50_Large6", (ep_df["panel"] == "TDC_DMPNN50") & (ep_df["n_valid_min"] >= 728)),
        ("Biogen_CB20_5", (ep_df["panel"] == "Biogen_CB20") & (ep_df["n_valid_min"] >= 141)),
        ("Biogen_CB20_All6", (ep_df["panel"] == "Biogen_CB20") & (ep_df["budget"].isin(["16", "32", "64", "full"]))),
    ]
    sum_rows = []
    for coh_name, mask in cohorts:
        sub = ep_df[mask]
        if len(sub) == 0:
            continue
        for (bud, mdl, cat, k_cand), g in sub.groupby(["budget", "model", "category", "K_candidates"]):
            sum_rows.append(
                {
                    "cohort": coh_name,
                    "n_endpoints": len(g),
                    "budget": bud,
                    "model": mdl,
                    "category": cat,
                    "K_candidates": int(k_cand),
                    "ex_loss_mean_pct": float(g["ex_vs_gric_mean_pct"].mean()),
                    "ex_loss_med_pct": float(g["ex_vs_gric_mean_pct"].median()),
                    "ex_loss_p90_worst_pct": float(g["ex_vs_gric_p90_worst_pct"].mean()),
                    "ex_loss_p10_best_pct": float(g["ex_vs_gric_p10_best_pct"].mean()),
                    "oracle_vs_gric_mean_pct": float(g["oracle_vs_gric_pct"].mean()),
                    "regret_vs_oracle_mean_pct": float(g["regret_vs_oracle_pct"].mean()),
                    "dec_slack_pct": float(g["dec_slack_pct"].mean()),
                    "dec_est_var_pct": float(g["dec_est_var_pct"].mean()),
                    "dec_est_abs_pct": float(g["dec_est_abs_pct"].mean()),
                    "dec_optimism_pct": float(g["dec_optimism_pct"].mean()),
                    "dec_shift_pct": float(g["dec_shift_pct"].mean()),
                    "gric_wins_loss_mean": int((g["ex_vs_gric_mean_pct"] > 1e-9).sum()),
                    "gric_wins_loss_p90": int((g["ex_vs_gric_p90_worst_pct"] > 1e-9).sum()),
                    "model_wins_loss_mean": int((g["ex_vs_gric_mean_pct"] < -1e-9).sum()),
                    "off_vs_gric_mean": float(g["off_vs_gric_mean"].mean()),
                    "off_vs_gric_p10_worst": float(g["off_vs_gric_p10_worst"].mean()),
                    "off_sd_mean": float(g["off_sd"].mean()),
                    "gric_wins_off_mean": int((g["off_vs_gric_mean"] < -1e-9).sum()),
                    "model_wins_off_mean": int((g["off_vs_gric_mean"] > 1e-9).sum()),
                    "surrogate_mismatch_off_delta": float(g["surrogate_mismatch_off_delta"].mean()),
                }
            )
    return ep_df, pd.DataFrame(sum_rows)


def run_val_regimes_cli(args: argparse.Namespace) -> int:
    import torch

    t_start = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    datasets = parse_datasets(args.datasets)
    seeds = tuple(args.seeds)
    sizes = sorted([(int((load_split(ds, seeds[0])["split"] == "train").sum()), ds) for ds in datasets], reverse=True)
    devs = [f"cuda:{g}" for g in args.gpus] if torch.cuda.is_available() and args.gpus else ["cpu"]
    tasks = [(ds, devs[i % len(devs)], seeds) for i, (_, ds) in enumerate(sizes)]

    all_rows: list[dict[str, object]] = []
    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            for res in ex.map(_run_one_tdc_val_regime, tasks):
                all_rows.extend(res)
    else:
        for t in tasks:
            all_rows.extend(_run_one_tdc_val_regime(t))

    if args.grover_cells is not None and args.biogen_chemberta_dir is not None:
        if args.grover_cells.is_file() and args.biogen_chemberta_dir.is_dir():
            all_rows.extend(_run_biogen_chemberta_panel(args.grover_cells, args.biogen_chemberta_dir, devs[0]))

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(args.output_dir / "t1_all_models_splits.csv", index=False)
    ep_df, sum_df = _aggregate_val_regime_summaries(df_all)
    ep_df.to_csv(args.output_dir / "t1_endpoint_means.csv", index=False)
    sum_df.to_csv(args.output_dir / "t1_cohort_summary.csv", index=False)
    print(f"Saved val-regimes CSVs ({len(df_all)} split rows) -> {args.output_dir} in {time.time() - t_start:.1f}s", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Subcommand 3: catboost-hpo
# ---------------------------------------------------------------------------


def _eval_catboost_ds(ds: str) -> dict[str, object]:
    import catboost as cb

    def preprocess_clean(rf_np: np.ndarray, tr_mask: np.ndarray) -> np.ndarray:
        x = np.array(rf_np, dtype=np.float64, copy=True)
        df_tr = pd.DataFrame(x[tr_mask])
        med = df_tr.median(axis=0, skipna=True).fillna(0.0).to_numpy(dtype=np.float64)
        xt_imp = np.where(np.isnan(x[tr_mask]), med[None, :], x[tr_mask])
        qs = pd.DataFrame(xt_imp).quantile([0.01, 0.99], axis=0).to_numpy(dtype=np.float64)
        lo, hi = qs[0], qs[1]
        xt_c = np.clip(xt_imp, lo, hi)
        mu = xt_c.mean(axis=0)
        sd = xt_c.std(axis=0)
        keep = sd > 1e-7
        x_sub = x[:, keep]
        x_imp = np.where(np.isnan(x_sub), med[keep][None, :], x_sub)
        return ((np.clip(x_imp, lo[keep], hi[keep]) - mu[keep]) / sd[keep]).astype(np.float32)

    rng_cfg = np.random.default_rng(2026)
    cb_bases = [
        {
            "depth": int(rng_cfg.choice([4, 5, 6, 7])),
            "learning_rate": float(10 ** rng_cfg.uniform(np.log10(0.02), np.log10(0.18))),
            "l2_leaf_reg": float(10 ** rng_cfg.uniform(np.log10(0.5), np.log10(30.0))),
            "random_strength": float(10 ** rng_cfg.uniform(np.log10(0.2), np.log10(8.0))),
            "rsm": float(rng_cfg.choice([0.08, 0.15, 0.25])),
            "subsample": float(rng_cfg.choice([0.7, 0.85, 1.0])),
        }
        for _ in range(6)
    ]
    cb_trees = (100, 250, 400)

    metric, task = metric_and_task(ds)
    is_clf = task == "classification"
    higher = metric != "mae"
    sp0 = load_split(ds, 0)
    y0 = load_labels(ds, sp0).astype(np.float64)
    rf0 = load_features("all", ds, sp0)[0]
    key0 = {(str(s), int(r)): i for i, (s, r) in enumerate(zip(sp0["source"], sp0["source_row_id"]))}

    cb_def_l, cb_ml_l, cb_hpo_full_l, cb_hpo_16_l = [], [], [], []
    for seed in range(3):
        sp = load_split(ds, seed)
        perm = [key0[(str(s), int(r))] for s, r in zip(sp["source"], sp["source_row_id"])]
        y, rf = y0[perm], rf0[perm]
        tr = (sp["split"] == "train").to_numpy()
        va = (sp["split"] == "valid").to_numpy()
        te = (sp["split"] == "test").to_numpy()
        x_mat = preprocess_clean(rf, tr)
        x_tr, y_tr = x_mat[tr], y[tr]
        x_va, y_va = x_mat[va], y[va]
        x_te, y_te = x_mat[te], y[te]

        def fit_cb_path(params: dict, n_iter: int = 400):
            kw = dict(
                iterations=n_iter,
                border_count=32,
                thread_count=6,
                random_seed=seed + 1,
                verbose=0,
                allow_writing_files=False,
                bootstrap_type="Bernoulli",
                **params,
            )
            if "subsample" not in kw:
                kw["subsample"] = 0.85
            if is_clf:
                m = cb.CatBoostClassifier(loss_function="Logloss", **kw)
                m.fit(x_tr, y_tr.astype(int))
                return m, 0.0, 1.0
            mu, sd = float(y_tr.mean()), max(float(y_tr.std()), 1e-8)
            m = cb.CatBoostRegressor(loss_function="MAE" if metric == "mae" else "RMSE", **kw)
            m.fit(x_tr, (y_tr - mu) / sd)
            return m, mu, sd

        def pred_cb(m, mu: float, sd: float, x_eval: np.ndarray, nt: int) -> np.ndarray:
            if is_clf:
                return m.predict_proba(x_eval, ntree_end=nt)[:, 1]
            return m.predict(x_eval, ntree_end=nt) * sd + mu

        m_def, mu_d, sd_d = fit_cb_path({"depth": 6, "rsm": 0.15, "subsample": 1.0}, 350)
        m_ml, mu_m, sd_m = fit_cb_path({"depth": 6, "random_strength": 2.0, "rsm": 0.15, "subsample": 1.0}, 350)
        cb_def_l.append(score_metric(y_te, pred_cb(m_def, mu_d, sd_d, x_te, 350), metric))
        cb_ml_l.append(score_metric(y_te, pred_cb(m_ml, mu_m, sd_m, x_te, 350), metric))

        cb_va_p, cb_te_s = [], []
        for bcfg in cb_bases:
            mc, muc, sdc = fit_cb_path(bcfg, max(cb_trees))
            for nt in cb_trees:
                cb_va_p.append(pred_cb(mc, muc, sdc, x_va, nt))
                cb_te_s.append(score_metric(y_te, pred_cb(mc, muc, sdc, x_te, nt), metric))
        cb_va_full = [score_metric(y_va, pv, metric) for pv in cb_va_p]
        cb_hpo_full_l.append(cb_te_s[int(np.argmax(cb_va_full) if higher else np.argmin(cb_va_full))])

        rng_d = np.random.default_rng(700 + seed)
        pos = np.flatnonzero(y_va > 0.5)
        neg = np.flatnonzero(y_va <= 0.5)
        d16_cb = []
        for _ in range(30):
            if is_clf and len(pos) and len(neg):
                p1, n1 = int(rng_d.choice(pos)), int(rng_d.choice(neg))
                rem = np.setdiff1d(np.arange(len(y_va)), [p1, n1])
                sub_i = np.concatenate([[p1, n1], rng_d.choice(rem, 14, replace=False)])
            else:
                sub_i = rng_d.choice(len(y_va), 16, replace=False)
            s_cb = [score_metric(y_va[sub_i], pv[sub_i], metric) for pv in cb_va_p]
            d16_cb.append(cb_te_s[int(np.argmax(s_cb) if higher else np.argmin(s_cb))])
        cb_hpo_16_l.append(float(np.mean(d16_cb)))

    return {
        "dataset": ds,
        "metric": metric,
        "CatB_Def": float(np.mean(cb_def_l)),
        "CatB_MapLPreset": float(np.mean(cb_ml_l)),
        "CatB_HPO18_v16": float(np.mean(cb_hpo_16_l)),
        "CatB_HPO18_Full": float(np.mean(cb_hpo_full_l)),
    }


def run_catboost_hpo_cli(args: argparse.Namespace) -> int:
    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    res_map: dict[str, dict[str, object]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(datasets)), mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(_eval_catboost_ds, datasets):
            res_map[str(r["dataset"])] = r
            print(f"  [Done] {r['dataset']:25s} at {time.time() - t0:.1f}s", flush=True)

    tf = None
    if args.t1_endpoint_csv.is_file():
        t1 = pd.read_csv(args.t1_endpoint_csv)
        tf = t1[(t1["panel"] == "TDC_GCN20") & (t1["budget"] == "full")]

    rows = []
    for ds in datasets:
        r = res_map[ds]
        row: dict[str, object] = {"dataset": ds, "metric": r["metric"]}
        if tf is not None:
            sub_t1 = tf[tf["dataset"] == ds].set_index("model")["off_mean"]
            row["Ridge_3000"] = float(sub_t1["Feat_Ridge_Fixed"])
            row["LGBM_Def"] = float(sub_t1["LGBM_Feat_Default"])
            row["LGBM_T1_36"] = float(sub_t1["LGBM_Feat_Tuned"])
        for k in ("CatB_Def", "CatB_MapLPreset", "CatB_HPO18_v16", "CatB_HPO18_Full"):
            row[k] = r[k]
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = args.output_dir / "catboost_hpo_audit.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved CatBoost HPO audit -> {out_csv}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Subcommand 4: expost-identities
# ---------------------------------------------------------------------------


def _fast_preprocess_cpu(raw: np.ndarray, tr_mask: np.ndarray) -> np.ndarray:
    arr = np.array(raw, dtype=np.float64, copy=True)
    x_tr = arr[tr_mask]
    if np.isnan(arr).any():
        med = np.nanmedian(x_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        nan_mask = ~np.isfinite(arr)
        if nan_mask.any():
            r_idx, c_idx = np.where(nan_mask)
            arr[r_idx, c_idx] = med[c_idx]
        x_tr = arr[tr_mask]
    lo, hi = np.quantile(x_tr, [0.01, 0.99], axis=0)
    np.clip(arr, lo, hi, out=arr)
    x_tr = arr[tr_mask]
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0)
    sd = np.where(sd > 0.0, sd, 1.0)
    return (arr - mu) / sd


def _ridge_cholesky(x_tr_raw: np.ndarray, y_tr: np.ndarray, x_te_raw: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    mu_x = x_tr_raw.mean(axis=0, keepdims=True)
    xc = x_tr_raw - mu_x
    xec = x_te_raw - mu_x
    ym = y_tr.mean(axis=0, keepdims=True)
    yc = y_tr - ym
    n, d = xc.shape
    if n <= d:
        g_mat = xc @ xc.T
        g_mat[np.diag_indices(n)] += lam
        c_fac = cho_factor(g_mat, lower=False, check_finite=False)
        dual = cho_solve(c_fac, yc, check_finite=False)
        return y_tr - lam * dual, (xec @ xc.T) @ dual + ym
    a_mat = xc.T @ xc
    a_mat[np.diag_indices(d)] += lam
    c_fac = cho_factor(a_mat, lower=False, check_finite=False)
    w = cho_solve(c_fac, xc.T @ yc, check_finite=False)
    return xc @ w + ym, xec @ w + ym


class _CachedRidgeM:
    """Factorizes (M_c^T M_c + lam I) or (M_c M_c^T + lam I) once per (dataset, seed)."""

    def __init__(self, m_tr: np.ndarray, m_te: np.ndarray, lam: float):
        self.lam = lam
        self.mu_m = m_tr.mean(axis=0, keepdims=True)
        self.mc = m_tr - self.mu_m
        self.mtec = m_te - self.mu_m
        n, d = self.mc.shape
        self.is_dual = n <= d
        if self.is_dual:
            g_mat = self.mc @ self.mc.T
            g_mat[np.diag_indices(n)] += lam
            self.fac = cho_factor(g_mat, lower=False, check_finite=False)
            self.k_em = self.mtec @ self.mc.T
        else:
            a_mat = self.mc.T @ self.mc
            a_mat[np.diag_indices(d)] += lam
            self.fac = cho_factor(a_mat, lower=False, check_finite=False)

    def predict(self, z_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        zm = z_tr.mean(axis=0, keepdims=True)
        zc = z_tr - zm
        if self.is_dual:
            dual = cho_solve(self.fac, zc, check_finite=False)
            return z_tr - self.lam * dual, self.k_em @ dual + zm
        w = cho_solve(self.fac, self.mc.T @ zc, check_finite=False)
        return self.mc @ w + zm, self.mtec @ w + zm


def _verify_split_identities(
    panel: str,
    ds: str,
    seed: int,
    task: str,
    m_tr: np.ndarray,
    m_te: np.ndarray,
    op_m: _CachedRidgeM,
    ry_tr: np.ndarray,
    ry_te: np.ndarray,
    h_all: np.ndarray,
    s_raw: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    tr_mask: np.ndarray,
    te_mask: np.ndarray,
    lam0: float = DEFAULT_RIDGE_ALPHA,
) -> dict[str, object]:
    is_clf = task == "classification"
    s_all = _clip_prob(s_raw) if is_clf else s_raw.copy()
    s_tr, s_te = s_all[tr_mask], s_all[te_mask]

    ht = np.array(h_all, dtype=np.float64, copy=True)
    ht_tr = ht[tr_mask]
    if np.isnan(ht).any():
        med = np.nanmedian(ht_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        nan_mask = ~np.isfinite(ht)
        if nan_mask.any():
            r_idx, c_idx = np.where(nan_mask)
            ht[r_idx, c_idx] = med[c_idx]
        ht_tr = ht[tr_mask]
    mu_h = ht_tr.mean(axis=0, keepdims=True)
    sd_h = ht_tr.std(axis=0, keepdims=True)
    sd_h = np.where(sd_h > 1e-8, sd_h, 1.0)
    h_std = (ht - mu_h) / sd_h
    h_tr, h_te = h_std[tr_mask], h_std[te_mask]

    pred_m_tr, pred_m_te = op_m.predict(np.column_stack([s_tr, h_tr]))
    rp_tr, rh_tr = pred_m_tr[:, 0], pred_m_tr[:, 1:]
    rp_te, rh_te = pred_m_te[:, 0], pred_m_te[:, 1:]
    s_perp_te = s_te - rp_te
    h_perp_te = h_te - rh_te

    pred_feat = ry_te
    u = y_te - pred_feat
    rr_te = _ridge_cholesky(m_tr, (y_tr - s_tr)[:, None], m_te, lam0)[1][:, 0]
    pred_gric_direct = s_te + rr_te
    pred_gric_fwl = ry_te + s_perp_te
    err_gric_fwl = float(np.max(np.abs(pred_gric_direct - pred_gric_fwl)))

    s_tr_sd = float(s_tr.std())
    s_tr_sd = s_tr_sd if s_tr_sd > 1e-8 else 1.0
    s_tilde_tr = (s_tr - s_tr.mean()) / s_tr_sd
    s_tilde_te = (s_te - s_tr.mean()) / s_tr_sd
    pred_stk_direct = _ridge_cholesky(np.column_stack([m_tr, s_tilde_tr]), y_tr[:, None], np.column_stack([m_te, s_tilde_te]), lam0)[1][:, 0]

    sc_tr = s_tilde_tr - s_tilde_tr.mean()
    yc_tr = y_tr - y_tr.mean()
    rs_tilde_tr = (rp_tr - s_tr.mean()) / s_tr_sd
    s_s_tilde = s_tilde_tr - rs_tilde_tr
    denom_s = float(sc_tr @ s_s_tilde)
    numer_y = float(yc_tr @ s_s_tilde)
    kappa_stack = denom_s / (denom_s + lam0)
    gam_stack_std = numer_y / (denom_s + lam0)
    gam_stack_raw = gam_stack_std / s_tr_sd
    pred_stk_fwl = ry_te + gam_stack_raw * s_perp_te
    err_stk_fwl = float(np.max(np.abs(pred_stk_direct - pred_stk_fwl)))

    pred_cat_direct = _ridge_cholesky(np.hstack([m_tr, h_tr]), y_tr[:, None], np.hstack([m_te, h_te]), lam0)[1][:, 0]
    hc_tr = h_tr - h_tr.mean(axis=0, keepdims=True)
    s_h_tr = h_tr - rh_tr
    a_cat = hc_tr.T @ s_h_tr
    a_cat[np.diag_indices(a_cat.shape[0])] += lam0
    c_fac = cho_factor(a_cat, lower=False, check_finite=False)
    w_h_cat = cho_solve(c_fac, s_h_tr.T @ yc_tr, check_finite=False)
    c_cat = h_perp_te @ w_h_cat
    pred_cat_fwl = ry_te + c_cat
    err_cat_fwl = float(np.max(np.abs(pred_cat_direct - pred_cat_fwl)))

    alpha = 0.5
    pred_avg_direct = alpha * s_te + (1.0 - alpha) * ry_te
    b_sys = ry_te - rp_te
    pred_avg_fwl = ry_te + alpha * s_perp_te - alpha * b_sys
    err_avg_fwl = float(np.max(np.abs(pred_avg_direct - pred_avg_fwl)))

    mse_feat = float(np.mean((y_te - pred_feat) ** 2))
    mse_gric = float(np.mean((y_te - pred_gric_direct) ** 2))
    mse_stk = float(np.mean((y_te - pred_stk_direct) ** 2))
    mse_cat = float(np.mean((y_te - pred_cat_direct) ** 2))
    mse_avg = float(np.mean((y_te - pred_avg_direct) ** 2))

    e_sp2 = float(np.mean(s_perp_te**2))
    gamma_star = float(np.mean(u * s_perp_te) / (e_sp2 + 1e-18))

    err_id_feat = abs((mse_feat - mse_gric) - e_sp2 * (2.0 * gamma_star - 1.0))
    err_id_stk = abs((mse_stk - mse_gric) - e_sp2 * ((gam_stack_raw - gamma_star) ** 2 - (1.0 - gamma_star) ** 2))
    g_sp = float(np.mean(2.0 * u * s_perp_te - s_perp_te**2))
    g_cat = float(np.mean(2.0 * u * c_cat - c_cat**2))
    err_id_cat = abs((mse_cat - mse_gric) - (g_sp - g_cat))
    rhs_avg = (alpha**2) * float(np.mean(b_sys**2)) + e_sp2 * ((alpha - gamma_star) ** 2 - (1.0 - gamma_star) ** 2) + 2.0 * alpha * float(np.mean(b_sys * (u - alpha * s_perp_te)))
    err_id_avg = abs((mse_avg - mse_gric) - rhs_avg)

    max_err = max(err_gric_fwl, err_stk_fwl, err_cat_fwl, err_avg_fwl, err_id_feat, err_id_stk, err_id_cat, err_id_avg)
    return {
        "panel": panel,
        "dataset": ds,
        "seed": seed,
        "task": task,
        "n_tr": int(tr_mask.sum()),
        "max_identity_err": max_err,
        "gamma_star": gamma_star,
        "kappa_stack": kappa_stack,
        "gamma_stack_std": gam_stack_std,
        "gamma_stack_raw": gam_stack_raw,
        "E_sp2": e_sp2,
        "E_bsys2": float(np.mean(b_sys**2)),
        "G_sp": g_sp,
        "G_cat": g_cat,
        "mse_feat_minus_gric": mse_feat - mse_gric,
        "mse_stk_minus_gric": mse_stk - mse_gric,
        "mse_cat_minus_gric": mse_cat - mse_gric,
        "mse_avg_minus_gric": mse_avg - mse_gric,
        "gric_beats_feat": int(mse_gric < mse_feat),
        "gric_beats_stk": int(mse_gric < mse_stk),
        "gric_beats_cat": int(mse_gric < mse_cat),
        "gric_beats_avg": int(mse_gric < mse_avg),
    }


def _aggregate_alpha_star_endpoint_cis(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact 5,000-resample endpoint bootstrap 95% CIs for Table S5 / Figure 4b."""
    rng = np.random.default_rng(42)
    rows = []
    for (pan, task), g in df.groupby(["panel", "task"], sort=True):
        ep_g = g.groupby("dataset").mean(numeric_only=True)
        n_ep = len(ep_g)
        ep_vals = ep_g["gamma_star"].to_numpy()
        boots = np.median(rng.choice(ep_vals, size=(5000, len(ep_vals)), replace=True), axis=1)
        lo_a, hi_a = np.quantile(boots, [0.025, 0.975])
        rows.append(
            {
                "panel": pan,
                "task": task,
                "n_endpoints": n_ep,
                "mean_alpha_star": float(ep_vals.mean()),
                "ep_median_alpha_star": float(np.median(ep_vals)),
                "ci95_lo": float(lo_a),
                "ci95_hi": float(hi_a),
                "mean_kappa_stack": float(ep_g["kappa_stack"].mean()),
                "mean_gamma_stack_std": float(ep_g["gamma_stack_std"].mean()),
                "wins_vs_feat": int((ep_g["mse_feat_minus_gric"] > 0).sum()),
                "wins_vs_stk": int((ep_g["mse_stk_minus_gric"] > 0).sum()),
                "wins_vs_cat": int((ep_g["mse_cat_minus_gric"] > 0).sum()),
                "wins_vs_avg": int((ep_g["mse_avg_minus_gric"] > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def run_expost_identities_cli(args: argparse.Namespace) -> int:
    t_start = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    if args.grover_cells is not None and args.biogen_chemberta_dir is not None:
        if args.grover_cells.is_file() and args.biogen_chemberta_dir.is_dir():
            entries = [e for e in json.loads(args.grover_cells.read_text())["entries"] if e["base"] == "grover_graph"]
            for assay in ("HLM", "MDR1_ER", "Sol", "hPPB", "rPPB", "RLM"):
                e0 = [e for e in entries if e["assay"] == assay and int(e["seed"]) == 1][0]
                with np.load(e0["input"], allow_pickle=False) as z_in:
                    x_raw = z_in["x"].astype(np.float64)
                    y_all = z_in["y"].astype(np.float64)
                for seed in range(1, 6):
                    e = [x for x in entries if x["assay"] == assay and int(x["seed"]) == seed][0]
                    tr_idx = np.asarray(e["gradient_FR"], dtype=np.int64)
                    with np.load(args.biogen_chemberta_dir / f"{assay}_seed{seed:03d}.npz", allow_pickle=True) as zp:
                        te_idx = zp["test_indices"].astype(np.int64)
                    with np.load(e["original_FR_arrays"], allow_pickle=False) as zg:
                        p_grover = zg["p"].astype(np.float64)
                        h_grover = zg["h"].astype(np.float64)
                    tr_mask = np.zeros(len(y_all), dtype=bool)
                    te_mask = np.zeros(len(y_all), dtype=bool)
                    tr_mask[tr_idx] = True
                    te_mask[te_idx] = True
                    m_std = _fast_preprocess_cpu(x_raw, tr_mask)
                    m_tr, m_te = m_std[tr_mask], m_std[te_mask]
                    y_tr, y_te = y_all[tr_mask], y_all[te_mask]
                    op_m = _CachedRidgeM(m_tr, m_te, DEFAULT_RIDGE_ALPHA)
                    ry_tr, ry_te = op_m.predict(y_tr[:, None])
                    rows.append(_verify_split_identities("Biogen_GROVER", assay, seed, "regression", m_tr, m_te, op_m, ry_tr[:, 0], ry_te[:, 0], h_grover, p_grover, y_tr, y_te, tr_mask, te_mask))

    has_can = args.canonical_cache_dir.is_dir()
    for ds in parse_datasets(args.datasets):
        _, task = metric_and_task(ds)
        sp0 = load_split(ds, 0)
        y0 = load_labels(ds, sp0).astype(np.float64)
        rf0 = load_features("all", ds, sp0)[0].astype(np.float64)
        key0 = {(str(s), int(ri)): i for i, (s, ri) in enumerate(zip(sp0["source"], sp0["source_row_id"]))}
        for seed in range(5):
            sp = load_split(ds, seed)
            perm = [key0[(str(s), int(ri))] for s, ri in zip(sp["source"], sp["source_row_id"])]
            y_all, rf = y0[perm], rf0[perm]
            tr_mask = (sp["split"] == "train").to_numpy()
            te_mask = (sp["split"] == "test").to_numpy()
            m_std = _fast_preprocess_cpu(rf, tr_mask)
            m_tr, m_te = m_std[tr_mask], m_std[te_mask]
            y_tr, y_te = y_all[tr_mask], y_all[te_mask]
            op_m = _CachedRidgeM(m_tr, m_te, DEFAULT_RIDGE_ALPHA)
            ry_tr, ry_te = op_m.predict(y_tr[:, None])
            for pnl, key in (("TDC_GCN20", "gcn"), ("TDC_DMPNN50", "dmpnn")):
                h_all, _, p_raw = load_gnn_cache(key, ds, seed, sp, require_oof=False, fit_on="train")
                rows.append(_verify_split_identities(pnl, ds, seed, task, m_tr, m_te, op_m, ry_tr[:, 0], ry_te[:, 0], h_all.astype(np.float64), p_raw.astype(np.float64), y_tr, y_te, tr_mask, te_mask))
            can_p = args.canonical_cache_dir / f"{ds}_seed{seed:03d}.npz"
            if has_can and can_p.is_file():
                with np.load(can_p, allow_pickle=False) as zc:
                    rows.append(_verify_split_identities("TDC_CanonicalGCN_clean", ds, seed, task, m_tr, m_te, op_m, ry_tr[:, 0], ry_te[:, 0], zc["h_clean_es"].astype(np.float64), zc["pred_clean_es"].astype(np.float64), y_tr, y_te, tr_mask, te_mask))

    df = pd.DataFrame(rows)
    out_csv = args.output_dir / "expost_win_decomposition_audit.csv"
    df.to_csv(out_csv, index=False)
    ci_df = _aggregate_alpha_star_endpoint_cis(df)
    ci_csv = args.output_dir / "expost_alpha_star_endpoint_ci_summary.csv"
    ci_df.to_csv(ci_csv, index=False)
    print(f"Verified {len(df)} splits (max identity error={df['max_identity_err'].max():.3e}) -> {out_csv}, {ci_csv} ({time.time() - t_start:.1f}s)", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    """Parse CLI subcommands for IS ablations, validation regimes, CatBoost HPO, and Proposition 1-2 verification."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ab = sub.add_parser("is-ablations", help="Run Dual-GCN 7-axis 100%% IS ablations (Table 6, Tables S4, S7-S12).")
    p_ab.add_argument("--datasets", default="all")
    p_ab.add_argument("--matched-dir", type=Path, default=RESULTS_ROOT / "matched")
    p_ab.add_argument("--canonical-cache-dir", type=Path, default=CACHE_ROOT / "canonical_gcn")
    p_ab.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "is_ablations")
    p_ab.add_argument("--device", default="cuda:0")
    p_ab.add_argument("--no-cache", action="store_true")

    p_vr = sub.add_parser("val-regimes", help="Run multi-regime linear/KRR/LightGBM benchmark (Table 2, Fig 3d, Table S27).")
    p_vr.add_argument("--datasets", default="all")
    p_vr.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p_vr.add_argument("--gpus", type=int, nargs="+", default=[0])
    p_vr.add_argument("--workers", type=int, default=4)
    p_vr.add_argument("--grover-cells", type=Path, default=None, help="Optional GROVER CELLS.json for Biogen ChemBERTa panel.")
    p_vr.add_argument("--biogen-chemberta-dir", type=Path, default=None, help="Optional Biogen ChemBERTa prediction cache dir.")
    p_vr.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "val_regimes")

    p_cb = sub.add_parser("catboost-hpo", help="Run CatBoost Default vs MapLight vs 18-config HPO audit (Table S15).")
    p_cb.add_argument("--datasets", default="dili,hia_hou,herg,caco2_wang,vdss_lombardo,lipophilicity_astrazeneca")
    p_cb.add_argument("--t1-endpoint-csv", type=Path, default=RESULTS_ROOT / "val_regimes" / "t1_endpoint_means.csv")
    p_cb.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "catboost_hpo")
    p_cb.add_argument("--workers", type=int, default=6)

    p_ex = sub.add_parser("expost-identities", help="Verify Proposition 1-2 FWL identities & endpoint alpha* CIs (Table S5, Fig 4b).")
    p_ex.add_argument("--datasets", default="all")
    p_ex.add_argument("--canonical-cache-dir", type=Path, default=CACHE_ROOT / "canonical_gcn")
    p_ex.add_argument("--grover-cells", type=Path, default=None, help="Optional GROVER CELLS.json for Biogen_GROVER cohort.")
    p_ex.add_argument("--biogen-chemberta-dir", type=Path, default=None, help="Optional Biogen split index cache dir.")
    p_ex.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "expost_identities")

    return parser.parse_args()


def main() -> int:
    """Dispatch IS ablations, validation-regime benchmark, CatBoost HPO, and Proposition 1-2 verification."""
    args = parse_args()
    if args.command == "is-ablations":
        return run_is_ablations_cli(args)
    if args.command == "val-regimes":
        return run_val_regimes_cli(args)
    if args.command == "catboost-hpo":
        return run_catboost_hpo_cli(args)
    if args.command == "expost-identities":
        return run_expost_identities_cli(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
