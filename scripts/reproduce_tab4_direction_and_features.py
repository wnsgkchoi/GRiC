#!/usr/bin/env python3
"""Reproduce equal-magnitude residual-vs-label direction controls and descriptor-family ablations.

Manuscript coverage:
    - Main Table 4: Equal-magnitude pure in-sample residual (y - p) versus centered-label
      (y - y_bar) direction controls on both the primary 20-epoch GCN and the stronger
      two-backbone panel (40-epoch GCN + 100-epoch D-MPNN), with 1,000-resample canonical
      cluster-bootstrap 95% CIs.
    - Supplementary Table S6: In-sample target and input controls (Centered, Self-h, Permuted).
    - Supplementary Table S9: MolLogP standardized ridge weights and omission refits on
      Lipophilicity and Solubility.
    - Supplementary Table S10: Leave-one-family-out refits, joint inputs ([m; p], [m; h]),
      11 descriptor subsets (lambda proportional to d_act vs fixed), top-k pre-selection,
      and family block-normalized ridge.

Subcommands:
    direction        Run equal-RMS residual vs label direction controls (Table 4).
    target-controls  Run Centered, Self-h, and Permuted in-sample controls (Table S6).
    mollogp          Run MolLogP standardized weight and omission refits (Table S9).
    feature-subsets  Run descriptor-family, joint-input, and block-normalized controls (Table S10).

Example:
    python scripts/reproduce_tab4_direction_and_features.py direction --matched-dir results/matched
    python scripts/reproduce_tab4_direction_and_features.py target-controls --matched-dir results/matched
    python scripts/reproduce_tab4_direction_and_features.py mollogp --matched-dir results/matched
    python scripts/reproduce_tab4_direction_and_features.py feature-subsets --matched-dir results/matched
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gric import (
    DEFAULT_RIDGE_ALPHA,
    PROBABILITY_CLIP_EPS,
    closed_form_ridge,
    closed_form_ridge_weights,
)
from recap.baselines.readouts import stacking_input
from recap.correction.residual import apply_additive
from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import (
    load_features,
    load_gnn_cache,
    load_labels,
    load_split,
    metric_and_task,
)
from recap.eval.metrics import score_metric
from recap.paths import RESULTS_ROOT
from recap.preprocess.manual import preprocess_encoder, preprocess_manual
from reproduce_tab3_matched_and_penalties import load_aligned_gcn_cache, resolve_cache_path

DESCRIPTOR_SUBSETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("maccs", ("maccs",)),
    ("rdkit2d", ("rdkit2d",)),
    ("erg", ("erg",)),
    ("rdkit2d+erg", ("rdkit2d", "erg")),
    ("rdkit2d+erg+maccs", ("rdkit2d", "erg", "maccs")),
    ("ecfp", ("ecfp",)),
    ("avalon", ("avalon",)),
    ("rdkit2d+erg+ecfp", ("rdkit2d", "erg", "ecfp")),
    ("drop_avalon", ("rdkit2d", "erg", "maccs", "ecfp")),
    ("ecfp+avalon", ("ecfp", "avalon")),
    ("all_5", ("rdkit2d", "erg", "maccs", "ecfp", "avalon")),
    ("dup2x_all5", ("rdkit2d", "erg", "maccs", "ecfp", "avalon") * 2),
)


def _canon_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol is not None else str(smiles)


def _paired_cluster_ci(
    y_true: np.ndarray,
    p_cand: np.ndarray,
    p_ref: np.ndarray,
    clusters: np.ndarray,
    kind: str,
    clf: bool,
    n_boot: int = 1000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Paired canonical-molecule bootstrap across seeds; positive favors ``p_cand``."""
    n_seeds = p_cand.shape[1]
    pc = np.clip(p_cand, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if clf else p_cand
    pr = np.clip(p_ref, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if clf else p_ref
    uniq, inv = np.unique(clusters, return_inverse=True)
    buckets = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)

    if kind in ("brier", "nll", "mae", "mse"):
        if kind in ("brier", "mse"):
            lc = np.mean((y_true[:, None] - pc) ** 2, axis=1)
            lr = np.mean((y_true[:, None] - pr) ** 2, axis=1)
        elif kind == "mae":
            lc = np.mean(np.abs(y_true[:, None] - pc), axis=1)
            lr = np.mean(np.abs(y_true[:, None] - pr), axis=1)
        else:
            lc = np.mean(-(y_true[:, None] * np.log(pc) + (1.0 - y_true[:, None]) * np.log(1.0 - pc)), axis=1)
            lr = np.mean(-(y_true[:, None] * np.log(pr) + (1.0 - y_true[:, None]) * np.log(1.0 - pr)), axis=1)
        diff_mol = lr - lc
        c_sum = np.array([diff_mol[b].sum() for b in buckets], dtype=np.float64)
        c_cnt = np.array([len(b) for b in buckets], dtype=np.float64)
        point = float(c_sum.sum() / c_cnt.sum())
        picks = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
        boots = c_sum[picks].sum(axis=1) / c_cnt[picks].sum(axis=1)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        return point, float(lo), float(hi)

    def eval_rank_diff(idx_arr: np.ndarray) -> float:
        yb = y_true[idx_arr]
        sc = np.mean([score_metric(yb, pc[idx_arr, j], kind) for j in range(n_seeds)])
        sr = np.mean([score_metric(yb, pr[idx_arr, j], kind) for j in range(n_seeds)])
        return float(sc - sr)

    point = eval_rank_diff(np.arange(len(y_true)))
    boots = np.empty(n_boot, dtype=np.float64)
    for b_idx in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([buckets[k] for k in pick])
        boots[b_idx] = eval_rank_diff(idx)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return point, float(lo), float(hi)


def _equal_rms_offsets(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    p_fit: np.ndarray,
    x_eval: np.ndarray,
    p_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit pure-IS residual and centered-label ridge offsets scaled to the smaller fitting RMS."""
    ym = float(y_fit.mean())
    pm = float(p_fit.mean())
    rm = ym - pm
    yc = y_fit - ym
    rc = yc - (p_fit - pm)

    weights, _ = closed_form_ridge_weights(x_fit, np.column_stack([rc, yc]), alpha=DEFAULT_RIDGE_ALPHA)
    xc_fit = x_fit - x_fit.mean(axis=0)
    xc_eval = x_eval - x_fit.mean(axis=0)
    q_fit = xc_fit @ weights
    q_eval = xc_eval @ weights

    rms_res = float(np.sqrt(np.mean(q_fit[:, 0] ** 2)))
    rms_lbl = float(np.sqrt(np.mean(q_fit[:, 1] ** 2)))
    rms_min = min(rms_res, rms_lbl)
    sc_res = rms_min / rms_res if rms_res > 1e-12 else 0.0
    sc_lbl = rms_min / rms_lbl if rms_lbl > 1e-12 else 0.0
    return p_eval + rm + sc_res * q_eval[:, 0], p_eval + rm + sc_lbl * q_eval[:, 1]


def run_direction_controls(
    matched_dir: Path,
    datasets: list[str],
    output_dir: Path,
    seeds: list[int] | None = None,
    include_strong_panel: bool = False,
) -> None:
    """Run equal-magnitude residual vs label direction controls (Table 4)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    key = ["source", "source_row_id"]
    seed_iter = list(range(1, 6)) if seeds is None else seeds
    rows_20: list[dict[str, object]] = []

    for ds in datasets:
        metric, task = metric_and_task(ds)
        clf = task == "classification"
        first = load_split(ds, seed_iter[0]).sort_values(key).reset_index(drop=True)
        fit_tv = (first["source"] == "train_val").to_numpy()
        y_all = load_labels(ds, first).astype(np.float64)
        raw = load_features("all", ds, first)[0]
        x_tv = preprocess_manual(raw, fit_tv).astype(np.float64)
        xf, xt = x_tv[fit_tv], x_tv[~fit_tv]
        yf, yt = y_all[fit_tv], y_all[~fit_tv]
        clusters = np.asarray([_canon_smiles(s) for s in first.loc[~fit_tv, "drug"].tolist()])

        res_cols, lbl_cols = [], []
        for seed in seed_iter:
            npz_path = resolve_cache_path(matched_dir, Path(ds) / f"seed_{seed:03d}" / "gnn_trainval.npz")
            with np.load(npz_path, allow_pickle=True) as z:
                saved = pd.DataFrame({k: z[k] for k in key}).assign(pos=np.arange(len(y_all)))
                ix = first[key].merge(saved, validate="one_to_one")["pos"].to_numpy()
                p = z["pred"][ix].astype(np.float64)
                if clf:
                    p = np.clip(p, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            pr_res, pr_lbl = _equal_rms_offsets(xf, yf, p[fit_tv], xt, p[~fit_tv])
            res_cols.append(pr_res)
            lbl_cols.append(pr_lbl)

        res_mat = np.column_stack(res_cols)
        lbl_mat = np.column_stack(lbl_cols)
        eval_kinds = list(dict.fromkeys(["brier", "nll", metric] if clf else ["mae", "mse", metric]))
        for k_m in eval_kinds:
            est, lo, hi = _paired_cluster_ci(yt, res_mat, lbl_mat, clusters, k_m, clf)
            rows_20.append(
                {
                    "panel": "tdc_gcn20_tv",
                    "pair": "pure_minrms",
                    "dataset": ds,
                    "task": task,
                    "official_metric": metric,
                    "metric": k_m,
                    "est": est,
                    "lo": lo,
                    "hi": hi,
                }
            )

    pd.DataFrame(rows_20).to_csv(output_dir / "direction_control_gcn20.csv", index=False)

    if include_strong_panel:
        rows_2bb: list[dict[str, object]] = []
        for ds in datasets:
            metric, task = metric_and_task(ds)
            clf = task == "classification"
            first = load_split(ds, 0).sort_values(key).reset_index(drop=True)
            te_mask = (first["split"] == "test").to_numpy()
            yt = load_labels(ds, first).astype(np.float64)[te_mask]
            clusters = np.asarray([_canon_smiles(s) for s in first.loc[te_mask, "drug"].tolist()])
            res_cols, lbl_cols = [], []
            for cache_ver in ("gcn_ep40", "dmpnn_ep100"):
                for seed in range(5):
                    sp = load_split(ds, seed)
                    y = load_labels(ds, sp).astype(np.float64)
                    tr = (sp["split"] == "train").to_numpy()
                    te = (sp["split"] == "test").to_numpy()
                    _, _, p = load_gnn_cache(cache_ver, ds, seed, sp, require_oof=False, fit_on="train")
                    if clf:
                        p = np.clip(p, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                    x = preprocess_manual(load_features("all", ds, sp)[0], tr).astype(np.float64)
                    pr_res, pr_lbl = _equal_rms_offsets(x[tr], y[tr], p[tr], x[te], p[te])
                    order = pd.MultiIndex.from_frame(sp.loc[te, key]).get_indexer(
                        pd.MultiIndex.from_frame(first.loc[te_mask, key])
                    )
                    res_cols.append(pr_res[order])
                    lbl_cols.append(pr_lbl[order])
            res_mat = np.column_stack(res_cols)
            lbl_mat = np.column_stack(lbl_cols)
            eval_kinds = ["brier", "nll", metric] if clf else ["mae", metric]
            for k_m in dict.fromkeys(eval_kinds):
                est, lo, hi = _paired_cluster_ci(yt, res_mat, lbl_mat, clusters, k_m, clf)
                rows_2bb.append(
                    {
                        "pair": "pure_is_eq_vs_pure_lbl_eq",
                        "dataset": ds,
                        "binary": clf,
                        "metric": "brier_or_mse" if k_m == "brier" else (f"official_{metric}" if k_m == metric and k_m not in ("brier", "nll") else k_m),
                        "est": est,
                        "lo": lo,
                        "hi": hi,
                    }
                )
        pd.DataFrame(rows_2bb).to_csv(output_dir / "direction_control_strong_panel.csv", index=False)


def run_target_controls(matched_dir: Path, datasets: list[str], seeds: list[int], output_csv: Path) -> None:
    """Evaluate in-sample Centered, Self-h, and Permuted target controls (Table S6)."""
    rows: list[dict[str, object]] = []
    for ds in datasets:
        metric, task = metric_and_task(ds)
        clf = task == "classification"
        for seed in seeds:
            split = load_split(ds, seed)
            y = load_labels(ds, split).astype(np.float64)
            tv = (split["split"] != "test").to_numpy()
            te = ~tv
            npz_path = resolve_cache_path(matched_dir, Path(ds) / f"seed_{seed:03d}" / "gnn_trainval.npz")
            h, _, p = load_aligned_gcn_cache(npz_path, split, y, tv)
            if clf:
                p = np.clip(p, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            x_m = preprocess_manual(load_features("all", ds, split)[0], tv).astype(np.float64)
            x_h = preprocess_encoder(h, tv).astype(np.float64)

            resid_is = y[tv] - p[tv]
            centered_y = y[tv] - float(y[tv].mean())
            perm_resid = np.random.default_rng(1000 + seed).permutation(resid_is)

            c_gric = closed_form_ridge(x_m[tv], resid_is, x_m[te], alpha=DEFAULT_RIDGE_ALPHA)
            c_cent = closed_form_ridge(x_m[tv], centered_y, x_m[te], alpha=DEFAULT_RIDGE_ALPHA)
            c_self = closed_form_ridge(x_h[tv], resid_is, x_h[te], alpha=DEFAULT_RIDGE_ALPHA)
            c_perm = closed_form_ridge(x_m[tv], perm_resid, x_m[te], alpha=DEFAULT_RIDGE_ALPHA)

            def sc(offset: np.ndarray | None) -> float:
                pred = p[te] if offset is None else apply_additive(p[te], offset.astype(np.float32), 1.0, task)
                return float(score_metric(y[te], pred, metric))

            rows.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "task": task,
                    "metric": metric,
                    "gric_is": sc(c_gric),
                    "centered": sc(c_cent),
                    "self_h_is": sc(c_self),
                    "permuted_is": sc(c_perm),
                    "gnn_only": sc(None),
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def run_mollogp_refits(
    matched_dir: Path,
    seeds: list[int],
    output_csv: Path,
    datasets: list[str] | None = None,
) -> None:
    """Evaluate MolLogP standardized ridge weights and omission refits (Table S9)."""
    key = ["source", "source_row_id"]
    ds_iter = ["lipophilicity_astrazeneca", "solubility_aqsoldb"] if datasets is None else datasets
    rows: list[dict[str, object]] = []
    for ds in ds_iter:
        split = load_split(ds, seeds[0]).sort_values(key).reset_index(drop=True)
        fit = (split["source"] == "train_val").to_numpy()
        y = load_labels(ds, split).astype(np.float64)
        yf, yt = y[fit], y[~fit]
        raw, _, names = load_features("all", ds, split)
        x = preprocess_manual(raw, fit).astype(np.float64)
        xf, xt = x[fit], x[~fit]
        (idx_logp,) = np.flatnonzero([s.split(":")[-1].lower() == "mollogp" for s in names])
        only_mask = np.arange(len(names)) == idx_logp

        preds_list = []
        for seed in seeds:
            npz_path = resolve_cache_path(matched_dir, Path(ds) / f"seed_{seed:03d}" / "gnn_trainval.npz")
            with np.load(npz_path, allow_pickle=False) as z:
                order = pd.MultiIndex.from_arrays([z[k] for k in key]).get_indexer(
                    pd.MultiIndex.from_frame(split[key])
                )
                preds_list.append(z["pred"][order].astype(np.float64))
        p_mat = np.column_stack(preds_list)
        pf, pt = p_mat[fit], p_mat[~fit]
        targets = yf[:, None] - pf
        w_all, b_all = closed_form_ridge_weights(xf, targets, alpha=DEFAULT_RIDGE_ALPHA)

        for method, cols in (("all", np.ones_like(only_mask)), ("omit_logP", ~only_mask), ("logP_only", only_mask)):
            beta, intercept = (
                (w_all, b_all)
                if method == "all"
                else closed_form_ridge_weights(xf[:, cols], targets, alpha=DEFAULT_RIDGE_ALPHA)
            )
            pred = pt + xt[:, cols] @ beta + intercept
            for j, seed in enumerate(seeds):
                logp_w = float(beta[idx_logp if method == "all" else 0, j]) if method != "omit_logP" else np.nan
                rank_w = int(1 + np.sum(np.abs(w_all[:, j]) > np.abs(w_all[idx_logp, j]))) if method == "all" else np.nan
                rows.append(
                    {
                        "dataset": ds,
                        "seed": seed,
                        "method": method,
                        "logp_weight": logp_w,
                        "abs_weight_rank": rank_w,
                        "base_mae": float(np.abs(yt - pt[:, j]).mean()),
                        "mae": float(np.abs(yt - pred[:, j]).mean()),
                    }
                )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def run_feature_subsets_and_joint_inputs(
    matched_dir: Path,
    datasets: list[str],
    seeds: list[int],
    output_dir: Path,
) -> None:
    """Evaluate leave-one-family-out, joint inputs, 11 subsets, and block-normalized ridge (Table S10)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fam_rows, joint_rows, subset_rows, block_rows = [], [], [], []
    key = ["source", "source_row_id"]

    for ds in datasets:
        metric, task = metric_and_task(ds)
        clf = task == "classification"
        for seed in seeds:
            split = load_split(ds, seed)
            y = load_labels(ds, split).astype(np.float64)
            tv = (split["split"] != "test").to_numpy()
            te = ~tv
            raw, fam, _ = load_features("all", ds, split)
            fam = np.asarray(fam)
            npz_path = resolve_cache_path(matched_dir, Path(ds) / f"seed_{seed:03d}" / "gnn_trainval.npz")
            h, _, p = load_aligned_gcn_cache(npz_path, split, y, tv)
            if clf:
                p = np.clip(p, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)

            x_m = preprocess_manual(raw, tv).astype(np.float64)
            x_h = preprocess_encoder(h, tv).astype(np.float64)
            x_mp = stacking_input(x_m, p, p, tv).astype(np.float64)
            x_mh = np.column_stack((x_m, x_h))
            resid = y[tv] - p[tv]

            def eval_loss(x_mat: np.ndarray) -> float:
                corr = closed_form_ridge(x_mat[tv], resid, x_mat[te], alpha=DEFAULT_RIDGE_ALPHA)
                pr = apply_additive(p[te], corr.astype(np.float32), 1.0, task)
                return float(np.mean((y[te] - pr) ** 2)) if clf else float(np.mean(np.abs(y[te] - pr)))

            loss_m = eval_loss(x_m)
            joint_rows.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "task": task,
                    "metric": metric,
                    "loss_m": loss_m,
                    "loss_mp": eval_loss(x_mp),
                    "loss_mh": eval_loss(x_mh),
                }
            )
            for cfg_name, mask_fn in (
                ("drop_rdkit2d", fam != "rdkit2d"),
                ("drop_ecfp", fam != "ecfp"),
                ("drop_maccs", fam != "maccs"),
                ("drop_avalon", fam != "avalon"),
                ("drop_erg", fam != "erg"),
                ("ecfp_only", fam == "ecfp"),
            ):
                fam_rows.append(
                    {
                        "dataset": ds,
                        "seed": seed,
                        "task": task,
                        "metric": metric,
                        "config": cfg_name,
                        "loss_all": loss_m,
                        "loss_cfg": eval_loss(x_m[:, mask_fn]),
                    }
                )

        # Subset scaling & block-normalized ridge across seeds simultaneously
        first = load_split(ds, seeds[0]).sort_values(key).reset_index(drop=True)
        fit_tv = (first["source"] == "train_val").to_numpy()
        y_f = load_labels(ds, first).astype(np.float64)
        raw_f, fam_f, _ = load_features("all", ds, first)
        fam_f = np.asarray(fam_f)
        x_tv = preprocess_manual(raw_f, fit_tv).astype(np.float64)
        xf, xt = x_tv[fit_tv], x_tv[~fit_tv]
        yf, yt = y_f[fit_tv], y_f[~fit_tv]
        d_act_all = int((xf.std(axis=0) > 1e-8).sum())

        pf_cols, pt_cols = [], []
        for seed in seeds:
            npz_path = resolve_cache_path(matched_dir, Path(ds) / f"seed_{seed:03d}" / "gnn_trainval.npz")
            with np.load(npz_path, allow_pickle=True) as z:
                ix = first[key].merge(
                    pd.DataFrame({k: z[k] for k in key}).assign(pos=np.arange(len(y_f))),
                    validate="one_to_one",
                )["pos"].to_numpy()
                pr = z["pred"][ix].astype(np.float64)
                if clf:
                    pr = np.clip(pr, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                pf_cols.append(pr[fit_tv])
                pt_cols.append(pr[~fit_tv])
        pf_mat = np.column_stack(pf_cols)
        pt_mat = np.column_stack(pt_cols)
        r_mat = yf[:, None] - pf_mat

        for sub_name, fams in DESCRIPTOR_SUBSETS:
            cols = np.concatenate([np.flatnonzero(fam_f == f) for f in fams])
            xf_s, xt_s = xf[:, cols], xt[:, cols]
            d_act = int((xf_s.std(axis=0) > 1e-8).sum())
            alpha_prop = DEFAULT_RIDGE_ALPHA * (d_act / d_act_all)
            for mode, alpha_val in (("fixed_3000", DEFAULT_RIDGE_ALPHA), ("prop_d", alpha_prop)):
                corr = closed_form_ridge(xf_s, r_mat, xt_s, alpha=alpha_val)
                losses = [
                    np.mean((yt - apply_additive(pt_mat[:, j], corr[:, j].astype(np.float32), 1.0, task)) ** 2)
                    if clf
                    else np.mean(np.abs(yt - apply_additive(pt_mat[:, j], corr[:, j].astype(np.float32), 1.0, task)))
                    for j in range(len(seeds))
                ]
                subset_rows.append(
                    {
                        "dataset": ds,
                        "task": task,
                        "metric": metric,
                        "subset": sub_name,
                        "d_raw": int(len(cols)),
                        "d_act": d_act,
                        "mode": mode,
                        "alpha": float(alpha_val),
                        "loss": float(np.mean(losses)),
                    }
                )

        weights_col = np.ones(xf.shape[1], dtype=np.float64)
        for fn in ("rdkit2d", "erg", "maccs", "ecfp", "avalon"):
            mf = fam_f == fn
            daf = max(int((xf[:, mf].std(axis=0) > 1e-8).sum()), 1)
            weights_col[mf] = 1.0 / np.sqrt(daf)
        corr_bal = closed_form_ridge(xf * weights_col, r_mat, xt * weights_col, alpha=6.2)
        losses_bal = [
            np.mean((yt - apply_additive(pt_mat[:, j], corr_bal[:, j].astype(np.float32), 1.0, task)) ** 2)
            if clf
            else np.mean(np.abs(yt - apply_additive(pt_mat[:, j], corr_bal[:, j].astype(np.float32), 1.0, task)))
            for j in range(len(seeds))
        ]
        block_rows.append({"dataset": ds, "task": task, "metric": metric, "alpha_bal": 6.2, "loss": float(np.mean(losses_bal))})

    pd.DataFrame(fam_rows).to_csv(output_dir / "feature_family_refits.csv", index=False)
    pd.DataFrame(joint_rows).to_csv(output_dir / "joint_inputs.csv", index=False)
    pd.DataFrame(subset_rows).to_csv(output_dir / "feature_subsets_scaling.csv", index=False)
    pd.DataFrame(block_rows).to_csv(output_dir / "block_normalized_ridge.csv", index=False)


def parse_args() -> argparse.Namespace:
    """Parse CLI subcommands."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dir = sub.add_parser("direction", help="Run equal-RMS residual vs label direction controls (Table 4).")
    p_dir.add_argument("--matched-dir", type=Path, default=RESULTS_ROOT / "matched")
    p_dir.add_argument("--datasets", default="all")
    p_dir.add_argument("--seeds", default="1:6")
    p_dir.add_argument("--include-strong-panel", action="store_true", help="Also score cached gcn_ep40 + dmpnn_ep100.")
    p_dir.add_argument("--out-dir", type=Path, default=RESULTS_ROOT / "direction_and_features")

    p_ctl = sub.add_parser("target-controls", help="Run Centered, Self-h, and Permuted controls (Table S6).")
    p_ctl.add_argument("--matched-dir", type=Path, default=RESULTS_ROOT / "matched")
    p_ctl.add_argument("--datasets", default="all")
    p_ctl.add_argument("--seeds", default="1:6")
    p_ctl.add_argument("--out", type=Path, default=RESULTS_ROOT / "direction_and_features" / "target_controls.csv")

    p_lp = sub.add_parser("mollogp", help="Run MolLogP standardized weight and omission refits (Table S9).")
    p_lp.add_argument("--matched-dir", type=Path, default=RESULTS_ROOT / "matched")
    p_lp.add_argument("--datasets", default="lipophilicity_astrazeneca,solubility_aqsoldb")
    p_lp.add_argument("--seeds", default="1:6")
    p_lp.add_argument("--out", type=Path, default=RESULTS_ROOT / "direction_and_features" / "mollogp_refits.csv")

    p_fs = sub.add_parser("feature-subsets", help="Run family, joint-input, and block-normalized controls (Table S10).")
    p_fs.add_argument("--matched-dir", type=Path, default=RESULTS_ROOT / "matched")
    p_fs.add_argument("--datasets", default="all")
    p_fs.add_argument("--seeds", default="1:6")
    p_fs.add_argument("--out-dir", type=Path, default=RESULTS_ROOT / "direction_and_features")

    return parser.parse_args()


def main() -> int:
    """Dispatch direction and descriptor-family subcommands."""
    args = parse_args()
    if args.command == "direction":
        run_direction_controls(
            args.matched_dir,
            parse_datasets(args.datasets),
            args.out_dir,
            seeds=parse_seeds(args.seeds),
            include_strong_panel=args.include_strong_panel,
        )
    elif args.command == "target-controls":
        run_target_controls(
            args.matched_dir,
            parse_datasets(args.datasets),
            parse_seeds(args.seeds),
            args.out,
        )
    elif args.command == "mollogp":
        run_mollogp_refits(
            args.matched_dir,
            parse_seeds(args.seeds),
            args.out,
            datasets=parse_datasets(args.datasets),
        )
    elif args.command == "feature-subsets":
        run_feature_subsets_and_joint_inputs(
            args.matched_dir,
            parse_datasets(args.datasets),
            parse_seeds(args.seeds),
            args.out_dir,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
