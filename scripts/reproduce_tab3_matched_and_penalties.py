#!/usr/bin/env python3
"""Reproduce matched TDC linear readouts, paired bootstrap CIs, mixtures, and penalty selection.

Manuscript coverage:
    - Main Table 3 & Figure 2a,b: Matched squared-error lambda=3000 comparisons (Frozen GCN,
      Feature-only, Equal averaging, Concat, Stacking IS, and GRiC) with 1,000-resample
      canonical-molecule cluster bootstrap 95% CIs.
    - Main Figure 3a,b & Supplementary Table S8: Leave-one-endpoint-out (LOEO) validation
      selection, fixed-vs-selected penalty comparisons, dense [600, 10000] grid,
      lambda = 1.24 * d_act, and closed-form fitting-set GCV / LOOCV selectors.
    - Supplementary Table S3: Per-endpoint paired test intervals.
    - Supplementary Table S7: Equal vs validation-weighted convex prediction mixtures.
    - Supplementary Table S11: Multi-metric summary and 5-method official mean ranks.

Subcommands:
    fit-matched     Train (or load cached) 20-epoch GCNs and evaluate matched readouts.
    summarize       Compute LOEO choices, validation regret, and paired bootstrap CIs.
    mixtures        Evaluate equal (w=0.5) and validation-selected convex mixtures (Table S7).
    dense-grid-gcv  Evaluate dense [600, 10000] penalty path and GCV / LOOCV (Figure 3b, Table S8).

Example:
    python scripts/reproduce_tab3_matched_and_penalties.py fit-matched --out results/matched
    python scripts/reproduce_tab3_matched_and_penalties.py summarize --input results/matched
    python scripts/reproduce_tab3_matched_and_penalties.py mixtures --cache-root results/matched
    python scripts/reproduce_tab3_matched_and_penalties.py dense-grid-gcv --matched-dir results/matched
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gric import (
    DEFAULT_RIDGE_ALPHA,
    PROBABILITY_CLIP_EPS,
    closed_form_ridge,
    gcv_and_loocv_select,
)
from recap.baselines.readouts import stacking_input
from recap.correction.residual import apply_additive
from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.eval.metrics import aligned, score_all, score_metric
from recap.paths import RESULTS_ROOT
from recap.preprocess.manual import preprocess_encoder, preprocess_manual

PENALTY_GRID: tuple[float, ...] = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0)
DENSE_ALPHAS: tuple[float, ...] = (
    600.0,
    1000.0,
    1500.0,
    2000.0,
    2423.0,
    2500.0,
    2738.0,
    3000.0,
    3300.0,
    3600.0,
    4000.0,
    4500.0,
    5000.0,
    10000.0,
)
GCV_LOOCV_GRID: np.ndarray = np.geomspace(30.0, 100000.0, 35)
READOUT_OPERATORS: tuple[str, ...] = (
    "residual_is",
    "residual",
    "manual",
    "concat",
    "stacking",
    "stacking_is",
)
INTERVAL_MODELS: tuple[str, ...] = (
    "residual_is",
    "gnn_only",
    "manual_fixed",
    "concat_fixed",
    "stacking_fixed",
    "stacking_is",
    "residual_fixed",
)
LOEO_OPERATORS: tuple[str, ...] = ("residual_is", "residual", "manual", "concat", "stacking")


def resolve_cache_path(root: Path, relative: Path) -> Path:
    """Locate ``relative`` under ``root``, ``evaluation/``, or partitioned ``part*/`` dirs."""
    candidates = [
        relative,
        relative.parent / "evaluation" / relative.name,
    ]
    for rel in candidates:
        direct = root / rel
        if direct.is_file():
            return direct
        matches = sorted(root.glob(f"part*/{rel.as_posix()}"))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous cache path for {rel}: {matches}")
    raise FileNotFoundError(root / relative)


def load_aligned_gcn_cache(
    path: Path,
    split: pd.DataFrame,
    y: np.ndarray,
    fit_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load cached embeddings, OOF scores, and full-pool GCN scores with row checks."""
    with np.load(path, allow_pickle=False) as cache:
        for field in ("source", "source_row_id", "split"):
            if not np.array_equal(cache[field], split[field].to_numpy()):
                raise ValueError(f"{path}: {field} order differs from split manifest.")
        if not np.array_equal(cache["y"], y):
            raise ValueError(f"{path}: labels differ from split manifest.")
        h = cache["h"]
        oof = cache["oof_pred"]
        pred = cache["pred"]
    if not np.isfinite(oof[fit_mask]).all() or not np.isnan(oof[~fit_mask]).all():
        raise ValueError(f"{path}: OOF scores must cover exactly the fitting rows.")
    if not (np.isfinite(pred).all() and np.isfinite(h).all() and len(h) == len(y) == len(pred)):
        raise ValueError(f"{path}: invalid GCN scores or embeddings.")
    return h, oof, pred


def train_fresh_gcn(
    split: pd.DataFrame,
    y: np.ndarray,
    dataset: str,
    seed: int,
    task: str,
    fit_on: str,
    destination: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train 3-fold OOF and full-pool 20-epoch GCNs deterministically on CPU."""
    import torch
    from recap.encoders import gnn

    cfg = gnn.GnnConfig(dataset=dataset, seed=seed, fit_on=fit_on, device="cpu", oof_folds=3)
    graphs = [gnn._mol_to_graph(smi, target) for smi, target in zip(split["drug"], y)]
    allowed = split["split"].isin(["train", "valid"] if fit_on == "trainval" else ["train"])
    fit_idx = np.flatnonzero(allowed)
    all_rows = np.arange(len(y))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        oof = np.full(len(y), np.nan, dtype=np.float32)
        for train_pos, hold_pos in gnn._oof_splits(cfg, split, y, fit_idx, task):
            model = gnn._fit_model(graphs, fit_idx[train_pos], cfg, task)
            oof[fit_idx[hold_pos]] = gnn._predict(model, graphs, fit_idx[hold_pos], cfg, task)
        model = gnn._fit_model(graphs, fit_idx, cfg, task)
        pred = gnn._predict(model, graphs, all_rows, cfg, task)
        h = gnn._embed(model, graphs, all_rows, cfg)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        h=h,
        oof_pred=oof,
        pred=pred,
        y=y,
        split=split["split"].to_numpy(dtype=str),
        source=split["source"].to_numpy(dtype=str),
        source_row_id=split["source_row_id"].to_numpy(),
    )
    return h, oof, pred


def fit_ridge_grid(
    x: np.ndarray,
    y_fit: np.ndarray,
    fit_mask: np.ndarray,
    eval_mask: np.ndarray,
    alphas: tuple[float, ...] | np.ndarray,
) -> np.ndarray:
    """Spectral multi-penalty ridge solver with an unpenalized intercept."""
    alpha_arr = np.asarray(alphas, dtype=np.float64)
    a = x[fit_mask].astype(np.float64)
    mu = a.mean(axis=0)
    a = a - mu
    y_mean = float(y_fit.mean())
    target = y_fit - y_mean
    if len(a) < a.shape[1]:
        eigvals, u_mat = np.linalg.eigh(a @ a.T)
        eigvals = np.maximum(eigvals, 0.0)
        proj = u_mat.T @ target
        weights = a.T @ (u_mat @ (proj[:, None] / (eigvals[:, None] + alpha_arr)))
    else:
        eigvals, v_mat = np.linalg.eigh(a.T @ a)
        eigvals = np.maximum(eigvals, 0.0)
        proj = v_mat.T @ (a.T @ target)
        weights = v_mat @ (proj[:, None] / (eigvals[:, None] + alpha_arr))
    return (x[eval_mask].astype(np.float64) - mu) @ weights + y_mean


def evaluate_readout_grid(
    gnn_tuple: tuple[np.ndarray, np.ndarray, np.ndarray],
    raw_features: np.ndarray,
    y: np.ndarray,
    fit_mask: np.ndarray,
    eval_mask: np.ndarray,
    task: str,
    alphas: tuple[float, ...],
    operators: tuple[str, ...],
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]:
    """Evaluate linear operators across a penalty grid on ``eval_mask``."""
    h, oof, base = gnn_tuple
    if task == "classification":
        oof = np.clip(oof, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
        base = np.clip(base, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
    m = preprocess_manual(raw_features, fit_mask)
    hp = preprocess_encoder(h, fit_mask)
    predictions: dict[str, np.ndarray] = {}
    raw_fixed: dict[str, np.ndarray] = {}

    for op in operators:
        if op == "concat":
            x = np.column_stack((hp, m))
        elif op in ("stacking", "stacking_is"):
            x = stacking_input(m, oof if op == "stacking" else base, base, fit_mask)
        else:
            x = m
        target = y[fit_mask].astype(np.float64)
        if op.startswith("residual"):
            target = target - (oof if op == "residual" else base)[fit_mask]
        pred = fit_ridge_grid(x, target, fit_mask, eval_mask, alphas)
        if op.startswith("residual"):
            if DEFAULT_RIDGE_ALPHA in alphas:
                idx_def = alphas.index(DEFAULT_RIDGE_ALPHA)
                raw_fixed[op] = base[eval_mask].astype(np.float64) + pred[:, idx_def]
            pred = np.column_stack([apply_additive(base[eval_mask], col, 1.0, task) for col in pred.T])
        elif task == "classification":
            pred = np.clip(pred, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
        predictions[op] = pred

    return predictions, base[eval_mask], raw_fixed


def _reference_sklearn_controls(
    gnn_tuple: tuple[np.ndarray, np.ndarray, np.ndarray],
    raw_features: np.ndarray,
    y: np.ndarray,
    fit_mask: np.ndarray,
    eval_mask: np.ndarray,
    task: str,
    choices: dict[str, float],
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """Evaluate sklearn Ridge comparators at fixed lambda=3000 and selected alpha."""
    h, oof, base = gnn_tuple
    if task == "classification":
        oof = np.clip(oof, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
        base = np.clip(base, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
    m = preprocess_manual(raw_features, fit_mask)
    inputs = {
        "manual": m,
        "residual": m,
        "concat": np.column_stack((preprocess_encoder(h, fit_mask), m)),
        "stacking": stacking_input(m, oof, base, fit_mask),
    }
    output: dict[str, np.ndarray] = {}
    raw_residual: np.ndarray | None = None
    for op, x in inputs.items():
        target = y[fit_mask].astype(np.float64)
        if op == "residual":
            target = target - oof[fit_mask]
        for alpha in {DEFAULT_RIDGE_ALPHA, choices[op]}:
            pred = Ridge(alpha=alpha).fit(x[fit_mask], target).predict(x[eval_mask]).astype(np.float32)
            if op == "residual":
                if alpha == DEFAULT_RIDGE_ALPHA:
                    raw_residual = base[eval_mask].astype(np.float64) + pred
                pred = apply_additive(base[eval_mask], pred, 1.0, task)
            elif task == "classification":
                pred = np.clip(pred, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            if alpha == DEFAULT_RIDGE_ALPHA:
                output[f"{op}_fixed"] = pred
            if alpha == choices[op]:
                output[f"{op}_tuned"] = pred
    return output, raw_residual


def run_matched_cell(dataset: str, seed: int, destination: Path, cache_root: Path | None) -> None:
    """Run one (dataset, seed) cell of the matched linear readout benchmark."""
    split = load_split(dataset, seed)
    y = load_labels(dataset, split)
    metric, task = metric_and_task(dataset)
    raw = load_features("all", dataset, split)[0]
    cell = destination / dataset / f"seed_{seed:03d}"
    cell.mkdir(parents=True, exist_ok=True)
    tr = (split["split"] == "train").to_numpy()
    va = (split["split"] == "valid").to_numpy()
    te = (split["split"] == "test").to_numpy()
    tv = tr | va

    def load_or_train(stage: str, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fname = f"gnn_{stage}.npz"
        if cache_root is not None:
            path = resolve_cache_path(cache_root, Path(dataset) / cell.name / fname)
            return load_aligned_gcn_cache(path, split, y, mask)
        return train_fresh_gcn(split, y, dataset, seed, task, stage, cell / fname)

    val_preds, _, _ = evaluate_readout_grid(
        load_or_train("train", tr), raw, y, tr, va, task, PENALTY_GRID, READOUT_OPERATORS
    )
    final_gnn = load_or_train("trainval", tv)
    test_preds, base_te, raw_fixed = evaluate_readout_grid(
        final_gnn, raw, y, tv, te, task, PENALTY_GRID, READOUT_OPERATORS
    )

    idx_def = PENALTY_GRID.index(DEFAULT_RIDGE_ALPHA)
    fixed = {op: test_preds[op][:, idx_def] for op in ("residual_is", "stacking_is")}
    fixed["gnn_only"] = base_te

    curves: list[dict[str, object]] = []
    choices: dict[str, float] = {}
    for op in READOUT_OPERATORS:
        val_scores = []
        for j, alpha in enumerate(PENALTY_GRID):
            v_sc = score_metric(y[va].astype(np.float64), val_preds[op][:, j], metric)
            val_scores.append(aligned(v_sc, metric))
            curves.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "operator": op,
                    "alpha": alpha,
                    "task": task,
                    "metric": metric,
                    "n_fit": int(tv.sum()),
                    "val_aligned": float(aligned(v_sc, metric)),
                    "test_value": float(
                        score_metric(y[te].astype(np.float64), test_preds[op][:, j], metric)
                    ),
                }
            )
        choices[op] = PENALTY_GRID[int(np.nanargmax(val_scores))]

    ref_controls, raw_oof = _reference_sklearn_controls(final_gnn, raw, y, tv, te, task, choices)
    fixed.update(ref_controls)
    fixed["equal_avg_fixed"] = 0.5 * fixed["gnn_only"].astype(np.float64) + 0.5 * fixed["manual_fixed"].astype(np.float64)

    metrics = [
        {
            "dataset": dataset,
            "seed": seed,
            "method": op,
            "metric": metric,
            "task": task,
            "official": float(score_metric(y[te].astype(np.float64), pred, metric)),
            **score_all(y[te], pred, task),
        }
        for op, pred in fixed.items()
    ]
    fields = {
        k: split.loc[te, k].to_numpy(dtype=int if k == "source_row_id" else str)
        for k in ("drug", "source_row_id", "source")
    }
    pd.DataFrame(metrics).to_csv(cell / "metrics.csv", index=False)
    pd.DataFrame(curves).to_csv(cell / "curves.csv", index=False)
    np.savez_compressed(
        cell / "pairs.npz",
        **fields,
        y=y[te],
        **fixed,
        raw_residual_is=raw_fixed["residual_is"],
        raw_residual_fixed=raw_oof,
    )


def _canonical_clusters(drugs: np.ndarray, y: np.ndarray, task: str) -> tuple[list[np.ndarray], dict[object, list[int]]]:
    groups: dict[tuple[str, str], list[int]] = {}
    for idx, smi in enumerate(drugs):
        mol = Chem.MolFromSmiles(str(smi))
        key = ("canonical", Chem.MolToSmiles(mol)) if mol is not None else ("invalid", str(smi))
        groups.setdefault(key, []).append(idx)
    members = [np.asarray(g, dtype=int) for g in groups.values()]
    strata: dict[object, list[int]] = {}
    for j, rows in enumerate(members):
        levels = np.unique(y[rows])
        profile: object = "all" if task == "regression" else ("mixed" if len(levels) > 1 else int(levels[0]))
        strata.setdefault(profile, []).append(j)
    return members, strata


def summarize_matched_outputs(
    input_dir: Path,
    output_dir: Path,
    datasets: list[str],
    seeds: list[int],
    resamples: int = 1000,
) -> None:
    """Compute LOEO penalty selection, validation regret, and paired cluster-bootstrap CIs."""
    curves_list, metrics_list, intervals = [], [], []
    for ds in datasets:
        metric, task = metric_and_task(ds)
        labels, keys, drugs, seed_scores = None, None, None, []
        for seed in seeds:
            cell = resolve_cache_path(input_dir, Path(ds) / f"seed_{seed:03d}" / "pairs.npz").parent
            curves_list.append(pd.read_csv(cell / "curves.csv"))
            metrics_list.append(pd.read_csv(cell / "metrics.csv"))
            with np.load(cell / "pairs.npz", allow_pickle=False) as arr:
                rows = pd.MultiIndex.from_arrays([arr["source"], arr["source_row_id"]])
                if labels is None:
                    keys, labels, drugs = rows, arr["y"].astype(np.float64), arr["drug"]
                order = rows.get_indexer(keys)
                seed_scores.append(np.stack([arr[m][order].astype(np.float64) for m in INTERVAL_MODELS]))

        def score_diffs(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            pts = np.array([[score_metric(labels[idx], p[idx], metric) for p in s] for s in seed_scores])
            return pts, aligned(pts[:, :1] - pts[:, 1:], metric)

        points, point_diff = score_diffs(np.arange(len(labels)))
        clusters, strata = _canonical_clusters(drugs, labels, task)
        rng = np.random.default_rng(20261107)
        boot_draws = []
        for _ in range(resamples):
            chosen = [rng.choice(ids, size=len(ids), replace=True) for ids in strata.values()]
            idx = np.concatenate([clusters[i] for ids in chosen for i in ids])
            boot_draws.append(score_diffs(idx)[1].mean(axis=0))
        lo, hi = np.percentile(boot_draws, [2.5, 97.5], axis=0)
        for j, right_m in enumerate(INTERVAL_MODELS[1:]):
            intervals.append(
                {
                    "dataset": ds,
                    "metric": metric,
                    "task": task,
                    "left": INTERVAL_MODELS[0],
                    "right": right_m,
                    "paired_mean": float(point_diff[:, j].mean()),
                    "paired_seed_sd": float(point_diff[:, j].std(ddof=1)) if len(seeds) > 1 else np.nan,
                    "ci_lower": float(lo[j]),
                    "ci_upper": float(hi[j]),
                    "left_mean": float(points[:, 0].mean()),
                    "right_mean": float(points[:, j + 1].mean()),
                    "n_clusters": len(clusters),
                    "n_seeds": len(seeds),
                    "resamples": resamples,
                }
            )

    all_curves = pd.concat(curves_list, ignore_index=True)
    choices_rows, regret_rows = [], []
    for op in LOEO_OPERATORS:
        block = all_curves[all_curves["operator"] == op].sort_values("alpha")
        v_mat = block.groupby(["dataset", "alpha"])["val_aligned"].mean().unstack()[list(PENALTY_GRID)]
        span = (v_mat.max(axis=1) - v_mat.min(axis=1)).replace(0.0, np.nan)
        regret = v_mat.rsub(v_mat.max(axis=1), axis=0).div(span, axis=0).fillna(0.0)
        for alpha, reg_val in regret.mean().items():
            regret_rows.append({"operator": op, "penalty": float(alpha), "regret": float(reg_val)})
        for ds, path in block.groupby("dataset"):
            sel = path.loc[path.groupby("seed")["val_aligned"].idxmax()].set_index("seed")
            fix = path[path["alpha"] == DEFAULT_RIDGE_ALPHA].set_index("seed")
            diff = (fix["test_value"] - sel["test_value"]).mean()
            holdout = regret.drop(ds)
            choices_rows.append(
                {
                    "operator": op,
                    "dataset": ds,
                    "loeo": float(holdout.mean().idxmin()) if len(holdout) else np.nan,
                    "fixed_minus_selected": float(aligned(diff, path["metric"].iloc[0])),
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(choices_rows).to_csv(output_dir / "penalty_choices.csv", index=False)
    pd.DataFrame(regret_rows).to_csv(output_dir / "validation_regret.csv", index=False)
    pd.DataFrame(intervals).to_csv(output_dir / "paired_effects.csv", index=False)
    all_metrics = pd.concat(metrics_list, ignore_index=True)
    all_metrics.to_csv(output_dir / "matched_metrics.csv", index=False)


def run_pure_is_mixtures(cache_root: Path, datasets: list[str], seeds: list[int], output_csv: Path) -> None:
    """Evaluate pure in-sample GRiC against equal and validation-weighted mixtures (Table S7)."""
    weights_grid = np.round(np.linspace(0.0, 1.0, 21), 2)
    rows: list[dict[str, object]] = []
    for ds in datasets:
        metric, task = metric_and_task(ds)
        clf = task == "classification"
        for seed in seeds:
            split = load_split(ds, seed)
            y = load_labels(ds, split).astype(np.float64)
            raw = load_features("all", ds, split)[0]
            tr = (split["split"] == "train").to_numpy()
            va = (split["split"] == "valid").to_numpy()
            te = (split["split"] == "test").to_numpy()
            tv = tr | va

            cell = Path(ds) / f"seed_{seed:03d}"
            _, _, p_tr_all = load_aligned_gcn_cache(
                resolve_cache_path(cache_root, cell / "gnn_train.npz"), split, y, tr
            )
            _, _, p_tv_all = load_aligned_gcn_cache(
                resolve_cache_path(cache_root, cell / "gnn_trainval.npz"), split, y, tv
            )
            if clf:
                p_tr_all = np.clip(p_tr_all, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                p_tv_all = np.clip(p_tv_all, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)

            x_tr = preprocess_manual(raw, tr).astype(np.float64)
            x_tv = preprocess_manual(raw, tv).astype(np.float64)

            val_feat = fit_ridge_grid(x_tr, y[tr], tr, va, PENALTY_GRID)
            test_feat = fit_ridge_grid(x_tv, y[tv], tv, te, PENALTY_GRID)
            if clf:
                val_feat = np.clip(val_feat, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                test_feat = np.clip(test_feat, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)

            idx_fix = PENALTY_GRID.index(DEFAULT_RIDGE_ALPHA)
            val_feat_scores = [
                aligned(score_metric(y[va], val_feat[:, j], metric), metric)
                for j in range(len(PENALTY_GRID))
            ]
            idx_sel = int(np.nanargmax(val_feat_scores))

            def pick_best_weight(feat_va: np.ndarray) -> float:
                best_w, best_sc = 0.5, -np.inf
                for w in weights_grid:
                    mix_va = (1.0 - w) * p_tr_all[va] + w * feat_va
                    sc = aligned(score_metric(y[va], mix_va, metric), metric)
                    if sc > best_sc + 1e-12:
                        best_sc, best_w = float(sc), float(w)
                return best_w

            w_fix = pick_best_weight(val_feat[:, idx_fix])
            w_sel = pick_best_weight(val_feat[:, idx_sel])

            corr_te = closed_form_ridge(x_tv[tv], y[tv] - p_tv_all[tv], x_tv[te], alpha=DEFAULT_RIDGE_ALPHA)
            gric_te = apply_additive(p_tv_all[te], corr_te.astype(np.float32), 1.0, task)

            def sc_te(pred: np.ndarray) -> float:
                return float(score_metric(y[te], pred, metric))

            rows.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "task": task,
                    "metric": metric,
                    "gric_is": sc_te(gric_te),
                    "fix_eq": sc_te(0.5 * p_tv_all[te] + 0.5 * test_feat[:, idx_fix]),
                    "fix_vw": sc_te((1.0 - w_fix) * p_tv_all[te] + w_fix * test_feat[:, idx_fix]),
                    "sel_eq": sc_te(0.5 * p_tv_all[te] + 0.5 * test_feat[:, idx_sel]),
                    "sel_vw": sc_te((1.0 - w_sel) * p_tv_all[te] + w_sel * test_feat[:, idx_sel]),
                    "w_fix": w_fix,
                    "w_sel": w_sel,
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def run_dense_grid_and_gcv(matched_dir: Path, datasets: list[str], output_csv: Path) -> None:
    """Evaluate dense [600, 10000] penalty path, 1.24*d_act, GCV, and LOOCV (Figure 3b, Table S8)."""
    rows: list[dict[str, object]] = []
    key = ["source", "source_row_id"]
    for ds in datasets:
        metric, task = metric_and_task(ds)
        clf = task == "classification"
        first = load_split(ds, 1).sort_values(key).reset_index(drop=True)
        fit_tv = (first["source"] == "train_val").to_numpy()
        y = load_labels(ds, first).astype(np.float64)
        raw = load_features("all", ds, first)[0]
        x_tv = preprocess_manual(raw, fit_tv).astype(np.float64)
        xf, xt = x_tv[fit_tv], x_tv[~fit_tv]
        yf, yt = y[fit_tv], y[~fit_tv]
        d_act = int((xf.std(axis=0) > 1e-8).sum())

        pf_list, pt_list = [], []
        for seed in range(1, 6):
            cell_npz = resolve_cache_path(matched_dir, Path(ds) / f"seed_{seed:03d}" / "gnn_trainval.npz")
            with np.load(cell_npz, allow_pickle=True) as z:
                saved = pd.DataFrame({k: z[k] for k in key}).assign(pos=np.arange(len(y)))
                ix = first[key].merge(saved, validate="one_to_one")["pos"].to_numpy()
                pred = z["pred"][ix].astype(np.float64)
                if clf:
                    pred = np.clip(pred, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                pf_list.append(pred[fit_tv])
                pt_list.append(pred[~fit_tv])

        pf_mat = np.column_stack(pf_list)
        pt_mat = np.column_stack(pt_list)
        r_mat = yf[:, None] - pf_mat

        def record_method(method_name: str, corr_mat: np.ndarray, alpha_med: float) -> None:
            preds = np.column_stack(
                [apply_additive(pt_mat[:, j], corr_mat[:, j].astype(np.float32), 1.0, task) for j in range(5)]
            )
            losses = [
                np.mean((yt - preds[:, j]) ** 2) if clf else np.mean(np.abs(yt - preds[:, j]))
                for j in range(5)
            ]
            offs = [score_metric(yt, preds[:, j], metric) for j in range(5)]
            rows.append(
                {
                    "dataset": ds,
                    "n_fit": int(len(yf)),
                    "task": task,
                    "metric": metric,
                    "method": method_name,
                    "alpha_med": float(alpha_med),
                    "loss": float(np.mean(losses)),
                    "official": float(np.mean(offs)),
                }
            )

        for alpha in (*DENSE_ALPHAS, float(d_act), 1.24 * float(d_act)):
            corr = closed_form_ridge(xf, r_mat, xt, alpha=alpha)
            if alpha == float(d_act):
                label = "alpha_eq_d_act"
            elif alpha == 1.24 * float(d_act):
                label = "alpha_1.24_d_act"
            else:
                label = f"alpha_{int(alpha)}"
            record_method(label, corr, alpha)

        gcv_preds, loo_preds = np.zeros_like(pt_mat), np.zeros_like(pt_mat)
        gcv_alphas, loo_alphas = [], []
        for j in range(5):
            sel = gcv_and_loocv_select(xf, r_mat[:, j], xt, GCV_LOOCV_GRID)
            gcv_preds[:, j] = sel["pred_gcv"]
            loo_preds[:, j] = sel["pred_loocv"]
            gcv_alphas.append(float(sel["alpha_gcv"]))
            loo_alphas.append(float(sel["alpha_loocv"]))
        record_method("auto_GCV", gcv_preds, float(np.median(gcv_alphas)))
        record_method("auto_LOOCV", loo_preds, float(np.median(loo_alphas)))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def parse_args() -> argparse.Namespace:
    """Parse CLI subcommands."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit-matched", help="Train/load 20-epoch GCNs and score matched readouts.")
    p_fit.add_argument("--datasets", default="all")
    p_fit.add_argument("--seeds", default="1:6")
    p_fit.add_argument("--out", type=Path, default=RESULTS_ROOT / "matched")
    p_fit.add_argument("--cache-root", type=Path, default=None)

    p_sum = sub.add_parser("summarize", help="Compute LOEO choices and paired bootstrap 95%% CIs.")
    p_sum.add_argument("--input", type=Path, default=RESULTS_ROOT / "matched")
    p_sum.add_argument("--out", type=Path, default=RESULTS_ROOT / "matched_summary")
    p_sum.add_argument("--datasets", default="all")
    p_sum.add_argument("--seeds", default="1:6")
    p_sum.add_argument("--resamples", type=int, default=1000)

    p_mix = sub.add_parser("mixtures", help="Evaluate convex mixtures vs in-sample GRiC (Table S7).")
    p_mix.add_argument("--cache-root", type=Path, default=RESULTS_ROOT / "matched")
    p_mix.add_argument("--datasets", default="all")
    p_mix.add_argument("--seeds", default="1:6")
    p_mix.add_argument("--out", type=Path, default=RESULTS_ROOT / "matched_summary" / "mixtures_is.csv")

    p_gcv = sub.add_parser("dense-grid-gcv", help="Evaluate dense penalty path and GCV/LOOCV (Fig 3b, Table S8).")
    p_gcv.add_argument("--matched-dir", type=Path, default=RESULTS_ROOT / "matched")
    p_gcv.add_argument("--datasets", default="all")
    p_gcv.add_argument("--out", type=Path, default=RESULTS_ROOT / "matched_summary" / "dense_grid_gcv.csv")

    return parser.parse_args()


def main() -> int:
    """Dispatch matched benchmark and penalty-selection subcommands."""
    args = parse_args()
    if args.command == "fit-matched":
        for ds in parse_datasets(args.datasets):
            for seed in parse_seeds(args.seeds):
                run_matched_cell(ds, seed, args.out, args.cache_root)
                print(f"Scored {ds} seed {seed}", flush=True)
    elif args.command == "summarize":
        summarize_matched_outputs(
            args.input,
            args.out,
            parse_datasets(args.datasets),
            parse_seeds(args.seeds),
            resamples=args.resamples,
        )
    elif args.command == "mixtures":
        run_pure_is_mixtures(
            args.cache_root,
            parse_datasets(args.datasets),
            parse_seeds(args.seeds),
            args.out,
        )
    elif args.command == "dense-grid-gcv":
        run_dense_grid_and_gcv(args.matched_dir, parse_datasets(args.datasets), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
