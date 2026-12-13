#!/usr/bin/env python3
"""Reproduce post-deployment adaptation on scarce unseen TDC validation molecules.

Manuscript coverage:
    - Main Figure 6a,b & Supplementary Table S5: Adapting the frozen train-only 20-epoch
      GCN on nested subsets of C in {16, 32, 64, 128, 256} unseen validation molecules
      under fixed sum-loss lambda=3000 (with descriptor imputation, percentile clipping,
      and standardization recomputed strictly within each C-molecule draw). Reports all
      eligible endpoints (n_valid >= C) and the common 8-endpoint subset (n_valid >= 256)
      for Frozen GCN, Mean shift, Feature-only, GRiC, unconstrained Free-gamma, and
      clipped gamma in [0, 1].

Example:
    python scripts/reproduce_fig6_tabS5_unseen_calibration.py \\
        --matched-dir results/matched \\
        --out results/unseen_calibration/tdc_unseen_calibration.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gric import DEFAULT_RIDGE_ALPHA, PROBABILITY_CLIP_EPS, closed_form_ridge_weights
from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.eval.metrics import score_metric
from recap.paths import RESULTS_ROOT
from reproduce_tab3_matched_and_penalties import resolve_cache_path

BUDGETS: tuple[int, ...] = (16, 32, 64, 128, 256)
NUM_DRAWS: int = 8


def _preprocess_within_draw(x_sub: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit median imputation, 1st/99th percentile clipping, and standardization on ``x_sub`` only."""
    med = np.nanmedian(x_sub, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    sub_imp = np.where(np.isfinite(x_sub), x_sub, med[None, :])
    te_imp = np.where(np.isfinite(x_test), x_test, med[None, :])
    q_lo, q_hi = np.quantile(sub_imp, [0.01, 0.99], axis=0)
    sub_clip = np.clip(sub_imp, q_lo[None, :], q_hi[None, :])
    te_clip = np.clip(te_imp, q_lo[None, :], q_hi[None, :])
    mu = sub_clip.mean(axis=0)
    sd = sub_clip.std(axis=0, ddof=0)
    sd_safe = np.where(sd > 1e-12, sd, 1.0)
    active = sd > 1e-12
    sub_std = np.where(active[None, :], (sub_clip - mu[None, :]) / sd_safe[None, :], 0.0)
    te_std = np.where(active[None, :], (te_clip - mu[None, :]) / sd_safe[None, :], 0.0)
    return sub_std, te_std


def _fit_calibration_readouts(
    x_tr: np.ndarray,
    p_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    p_te: np.ndarray,
    alpha: float = DEFAULT_RIDGE_ALPHA,
) -> tuple[dict[str, np.ndarray], float]:
    """Fit Frozen, Mean shift, Feature-only, GRiC, Free-gamma, and Clipped-gamma readouts."""
    ym = float(y_tr.mean())
    pm = float(p_tr.mean())
    rm = ym - pm
    yc = y_tr - ym
    pc = p_tr - pm

    weights, _ = closed_form_ridge_weights(x_tr, np.column_stack([yc, pc]), alpha=alpha)
    xm = x_tr.mean(axis=0)
    q_tr = (x_tr - xm) @ weights
    q_te = (x_te - xm) @ weights

    sy = yc - q_tr[:, 0]
    sp = pc - q_tr[:, 1]
    denom = float(pc @ sp)
    num_delta = float(pc @ (sy - sp))
    p_var = float(np.var(p_tr))
    g_free = float((pc @ sy) / (denom + 1e-12)) if denom > 1e-10 else 1.0
    g_clip = float(np.clip(g_free, 0.0, 1.0))
    g_shrink = 1.0 + (num_delta / (denom + 30.0 * p_var + 1e-12))

    pred_feat = ym + q_te[:, 0]
    p_perp_te = p_te - (pm + q_te[:, 1])
    pred_gric = p_te + rm + (q_te[:, 0] - q_te[:, 1])

    p_var_safe = p_var if p_var > 1e-12 else 1.0
    a_cal = float(np.cov(p_tr, y_tr, ddof=0)[0, 1] / p_var_safe) if p_var > 1e-12 else 1.0

    preds = {
        "frozen": p_te.copy(),
        "mean_shift": p_te + rm,
        "affine": ym + a_cal * (p_te - pm),
        "feature_only": pred_feat,
        "equal_avg": 0.5 * p_te + 0.5 * pred_feat,
        "shift_equal_avg": 0.5 * (p_te + rm) + 0.5 * pred_feat,
        "gamma_050": pred_feat + 0.50 * p_perp_te,
        "gamma_075": pred_feat + 0.75 * p_perp_te,
        "gric": pred_gric,
        "free_gamma": pred_feat + g_free * p_perp_te,
        "clipped_gamma": pred_feat + g_clip * p_perp_te,
        "shrink_gamma": pred_feat + g_shrink * p_perp_te,
    }
    return preds, g_free


def run_unseen_calibration(
    matched_dir: Path,
    datasets: list[str],
    seeds: list[int],
    output_csv: Path,
    penalty_policy: str = "sum3000",
) -> None:
    """Evaluate unseen validation calibration across C in {16, 32, 64, 128, 256} (Figure 6, Table S5)."""
    key = ["source", "source_row_id"]
    rows: list[dict[str, object]] = []
    for ds in datasets:
        metric, task = metric_and_task(ds)
        clf = task == "classification"
        first = load_split(ds, seeds[0]).sort_values(key).reset_index(drop=True)
        fit_tv = (first["source"] == "train_val").to_numpy()
        y_all = load_labels(ds, first).astype(np.float64)
        raw_f = load_features("all", ds, first)[0]
        raw = np.where(np.isfinite(raw_f), raw_f, np.nan).astype(np.float64)
        raw_te = raw[~fit_tv]
        yt = y_all[~fit_tv]

        for seed in seeds:
            sp_df = load_split(ds, seed).sort_values(key).reset_index(drop=True)
            npz_path = resolve_cache_path(matched_dir, Path(ds) / f"seed_{seed:03d}" / "gnn_train.npz")
            with np.load(npz_path, allow_pickle=True) as z:
                saved = pd.DataFrame({k: z[k] for k in key}).assign(pos=np.arange(len(y_all)))
                ix_tr = sp_df[key].merge(saved, validate="one_to_one")["pos"].to_numpy()
                pred_tr = z["pred"][ix_tr].astype(np.float64)
                if clf:
                    pred_tr = np.clip(pred_tr, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                is_val = z["split"][ix_tr] == "valid"

            val_indices = np.flatnonzero(is_val)
            n_va = len(val_indices)
            rng_seed = 10000 + 100 * seed + (abs(sum(ord(c) for c in ds)) % 97)
            rng = np.random.default_rng(rng_seed)

            for draw in range(NUM_DRAWS):
                perm_va = rng.permutation(val_indices)
                for budget in BUDGETS:
                    if n_va < budget:
                        continue
                    sub_idx = perm_va[:budget]
                    x_sub_tr, x_sub_te = _preprocess_within_draw(raw[sub_idx], raw_te)
                    alpha_val = 3.0 * float(budget) if penalty_policy == "mean3" else DEFAULT_RIDGE_ALPHA
                    preds, g_free = _fit_calibration_readouts(
                        x_sub_tr,
                        pred_tr[sub_idx],
                        y_all[sub_idx],
                        x_sub_te,
                        pred_tr[~fit_tv],
                        alpha=alpha_val,
                    )
                    rec: dict[str, object] = {
                        "dataset": ds,
                        "seed": seed,
                        "draw": draw,
                        "budget": budget,
                        "n_va": n_va,
                        "task": task,
                        "metric": metric,
                        "g_free": g_free,
                    }
                    for m_k, arr_raw in preds.items():
                        arr = np.clip(arr_raw, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if clf else arr_raw
                        loss_val = float(np.mean((yt - arr) ** 2)) if clf else float(np.mean(np.abs(yt - arr)))
                        rec[f"loss_{m_k}"] = loss_val
                        rec[f"off_{m_k}"] = float(score_metric(yt, arr, metric))
                    rows.append(rec)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(rows)
    df_out.to_csv(output_csv, index=False)
    print(f"Wrote {len(df_out)} unseen-calibration rows to {output_csv}", flush=True)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--matched-dir", type=Path, default=RESULTS_ROOT / "matched")
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--seeds", default="1:6")
    parser.add_argument(
        "--penalty-policy",
        choices=("sum3000", "mean3"),
        default="sum3000",
        help="Stage-2 penalty policy: fixed sum-loss 3000 ('sum3000') or budget-scaled 3*C ('mean3').",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=RESULTS_ROOT / "unseen_calibration" / "tdc_unseen_calibration.csv",
    )
    return parser.parse_args()


def main() -> int:
    """Run TDC unseen validation molecule adaptation."""
    args = parse_args()
    run_unseen_calibration(
        args.matched_dir,
        parse_datasets(args.datasets),
        parse_seeds(args.seeds),
        args.out,
        penalty_policy=args.penalty_policy,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
