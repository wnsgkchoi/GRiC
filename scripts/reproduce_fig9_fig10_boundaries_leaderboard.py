#!/usr/bin/env python3
"""Reproduce target-skewness log-target refits, probability clipping / logit offsets, and leaderboard checks.

Manuscript coverage:
    - Main Figure 9a,b & Supplementary Table S15: Exploratory regression target excess
      kurtosis association with validation-optimal lambda* (rho=0.82, p=0.007) and
      natural-log target (ln y) refits across the four positive Spearman endpoints
      (VDss, Half-life, CL-Micro, CL-Hepato) for pure-IS GRiC, Stacking (IS), Concat,
      and Feature-only.
    - Main Figure 10a,b & Supplementary Table S16: Binary probability-space clipping
      frequencies and L2-penalized BCE logit-offset controls (:class:`LogitOffsetGRiC`,
      both fixed lambda=3000 and validation-selected lambda) across all 13 binary TDC tasks.
    - Supplementary Table S17: Comparison of five-seed GRiC test means against the
      dated 2 July 2026 TDC ADMET leaderboard snapshot.

Subcommands:
    kurtosis-and-log  Run regression kurtosis correlation and ln(y) target refits (Fig 9, Table S15).
    logit-offset      Run probability clipping and LogitOffsetGRiC controls (Fig 10, Table S16).
    leaderboard       Compare primary GRiC scores against the 2026-07-02 leaderboard snapshot (Table S17).

Example:
    python scripts/reproduce_fig9_fig10_boundaries_leaderboard.py kurtosis-and-log --matched-dir results/matched
    python scripts/reproduce_fig9_fig10_boundaries_leaderboard.py logit-offset --matched-dir results/matched
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gric import DEFAULT_RIDGE_ALPHA, PROBABILITY_CLIP_EPS, LogitOffsetGRiC
from recap.baselines.readouts import stacking_input
from recap.data.datasets import ADMET_DATASETS, parse_datasets, parse_seeds
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.eval.calibration import brier_score, ece
from recap.eval.metrics import LOWER_IS_BETTER, aligned, score_metric
from recap.paths import RESULTS_ROOT
from recap.preprocess.manual import preprocess_encoder, preprocess_manual
from reproduce_tab3_matched_and_penalties import (
    PENALTY_GRID,
    fit_ridge_grid,
    load_aligned_gcn_cache,
    resolve_cache_path,
    train_fresh_gcn,
)

POSITIVE_SPEARMAN_ENDPOINTS: tuple[str, ...] = (
    "vdss_lombardo",
    "half_life_obach",
    "clearance_microsome_az",
    "clearance_hepatocyte_az",
)
BINARY_CLASSIFICATION_ENDPOINTS: tuple[str, ...] = tuple(
    ds for ds in ADMET_DATASETS if metric_and_task(ds)[1] == "classification"
)


def run_kurtosis_and_log_targets(
    matched_dir: Path | None,
    datasets: list[str],
    seeds: list[int],
    output_dir: Path,
) -> None:
    """Compute regression kurtosis vs lambda* (Fig 9a) and ln(y) refits (Fig 9b, Table S15)."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if matched_dir is not None and matched_dir.exists():
        reg_tasks = []
        for ds in ADMET_DATASETS:
            if metric_and_task(ds)[1] != "regression":
                continue
            try:
                resolve_cache_path(matched_dir, Path(ds) / f"seed_{seeds[0]:03d}" / "curves.csv")
                reg_tasks.append(ds)
            except FileNotFoundError:
                continue
        kurt_rows: list[dict[str, object]] = []
        for ds in reg_tasks:
            opt_is, opt_oof, kurts = [], [], []
            for seed in seeds:
                sp = load_split(ds, seed)
                yf = load_labels(ds, sp)[sp["split"].isin(["train", "valid"]).to_numpy()].astype(np.float64)
                kurts.append(float(kurtosis(yf, fisher=True, bias=False)))
                curves_csv = resolve_cache_path(matched_dir, Path(ds) / f"seed_{seed:03d}" / "curves.csv")
                cdf = pd.read_csv(curves_csv)
                for op, bucket in (("residual_is", opt_is), ("residual", opt_oof)):
                    sub = cdf[cdf["operator"] == op].sort_values("alpha")
                    bucket.append(float(sub.loc[sub["val_aligned"].idxmax(), "alpha"]))
            kurt_rows.append(
                {
                    "dataset": ds,
                    "excess_kurtosis": float(np.mean(kurts)),
                    "opt_lambda_is_median": float(np.median(opt_is)),
                    "opt_lambda_oof_median": float(np.median(opt_oof)),
                }
            )
        if kurt_rows:
            kdf = pd.DataFrame(kurt_rows)
            kdf.to_csv(output_dir / "regression_kurtosis_lambda.csv", index=False)
            if len(kdf) >= 2:
                res_sp = spearmanr(kdf["excess_kurtosis"], kdf["opt_lambda_is_median"])
                print(f"Kurtosis vs lambda* Spearman rho={res_sp.statistic:.3f} (p={res_sp.pvalue:.4f})", flush=True)

    log_rows: list[dict[str, object]] = []
    for ds in datasets:
        for seed in seeds:
            split = load_split(ds, seed)
            raw_labels = load_labels(ds, split).astype(np.float64)
            if not np.all(np.isfinite(raw_labels) & (raw_labels > 0.0)):
                raise ValueError(f"{ds} contains non-positive or non-finite labels.")
            fit = split["split"].isin(("train", "valid")).to_numpy()
            test = split["split"].eq("test").to_numpy()
            features = preprocess_manual(load_features("all", ds, split)[0], fit)

            with tempfile.TemporaryDirectory() as scratch:
                for scale_name, labels_fit in (("supplied", raw_labels), ("logarithm", np.log(raw_labels))):
                    gnn_tup = train_fresh_gcn(
                        split,
                        labels_fit.astype(np.float32),
                        ds,
                        seed,
                        "regression",
                        "trainval",
                        Path(scratch) / "gnn.npz",
                    )
                    emb, oof, base = gnn_tup
                    target = labels_fit[fit].astype(np.float64)
                    inputs = {
                        "manual": (features, target, False),
                        "concat": (np.column_stack((preprocess_encoder(emb, fit), features)), target, False),
                        "stacking_is": (stacking_input(features, base, base, fit), target, False),
                        "stacking_oof": (stacking_input(features, oof, base, fit), target, False),
                        "residual_is": (features, target - base[fit], True),
                        "residual_oof": (features, target - oof[fit], True),
                    }
                    preds: dict[str, np.ndarray] = {"gnn_only": base[test]}
                    for op_name, (x_mat, y_t, add_base) in inputs.items():
                        p_out = fit_ridge_grid(x_mat, y_t, fit, test, np.array([DEFAULT_RIDGE_ALPHA]))[:, 0]
                        preds[op_name] = base[test] + p_out if add_base else p_out
                    for op_name, pred_vec in preds.items():
                        log_rows.append(
                            {
                                "dataset": ds,
                                "seed": seed,
                                "operator": op_name,
                                "alpha": DEFAULT_RIDGE_ALPHA,
                                "target_scale": scale_name,
                                "test_sp": float(score_metric(raw_labels[test], pred_vec, "spearman")),
                            }
                        )

    pd.DataFrame(log_rows).to_csv(output_dir / "log_target_refits.csv", index=False)


def _nll_binary(y_true: np.ndarray, prob: np.ndarray) -> float:
    pc = np.clip(prob, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
    return float(-np.mean(y_true * np.log(pc) + (1.0 - y_true) * np.log(1.0 - pc)))


def run_clipping_and_logit_offsets(
    matched_dir: Path,
    datasets: list[str],
    seeds: list[int],
    output_csv: Path,
) -> None:
    """Evaluate binary probability clipping and fixed/tuned LogitOffsetGRiC (Fig 10, Table S16)."""
    rows: list[dict[str, object]] = []
    for ds in datasets:
        metric, task = metric_and_task(ds)
        if task != "classification":
            continue
        for seed in seeds:
            split = load_split(ds, seed)
            y = load_labels(ds, split).astype(np.float64)
            raw = load_features("all", ds, split)[0]
            tr = (split["split"] == "train").to_numpy()
            va = (split["split"] == "valid").to_numpy()
            te = (split["split"] == "test").to_numpy()
            tv = tr | va

            cell = Path(ds) / f"seed_{seed:03d}"
            _, _, p_tr = load_aligned_gcn_cache(
                resolve_cache_path(matched_dir, cell / "gnn_train.npz"), split, y, tr
            )
            _, _, p_tv = load_aligned_gcn_cache(
                resolve_cache_path(matched_dir, cell / "gnn_trainval.npz"), split, y, tv
            )
            with np.load(resolve_cache_path(matched_dir, cell / "pairs.npz"), allow_pickle=False) as z:
                raw_prob_is = z["raw_residual_is"].astype(np.float64)
                prob_is = z["residual_is"].astype(np.float64)

            x_tr = preprocess_manual(raw, tr).astype(np.float64)
            x_tv = preprocess_manual(raw, tv).astype(np.float64)

            best_alpha, best_val = DEFAULT_RIDGE_ALPHA, -np.inf
            for alpha in PENALTY_GRID:
                est_va = LogitOffsetGRiC(alpha=alpha, preprocess=False).fit(x_tr[tr], y[tr], p_tr[tr])
                pred_va = est_va.predict_proba(x_tr[va], p_tr[va])
                sc = aligned(float(score_metric(y[va], pred_va, metric)), metric)
                if sc > best_val + 1e-12:
                    best_val, best_alpha = sc, float(alpha)

            logit_fix = (
                LogitOffsetGRiC(alpha=DEFAULT_RIDGE_ALPHA, preprocess=False)
                .fit(x_tv[tv], y[tv], p_tv[tv])
                .predict_proba(x_tv[te], p_tv[te])
            )
            logit_sel = (
                LogitOffsetGRiC(alpha=best_alpha, preprocess=False)
                .fit(x_tv[tv], y[tv], p_tv[tv])
                .predict_proba(x_tv[te], p_tv[te])
            )

            yt = y[te]
            clip_frac = float(
                np.mean((raw_prob_is < PROBABILITY_CLIP_EPS) | (raw_prob_is > 1.0 - PROBABILITY_CLIP_EPS))
            )
            rows.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "metric": metric,
                    "clip_frac": clip_frac,
                    "selected_alpha": best_alpha,
                    "prob_is_official": float(score_metric(yt, prob_is, metric)),
                    "prob_is_brier": float(brier_score(yt, prob_is)),
                    "prob_is_nll": _nll_binary(yt, prob_is),
                    "prob_is_ece": float(ece(yt, prob_is)),
                    "logit_fix_official": float(score_metric(yt, logit_fix, metric)),
                    "logit_fix_brier": float(brier_score(yt, logit_fix)),
                    "logit_fix_nll": _nll_binary(yt, logit_fix),
                    "logit_fix_ece": float(ece(yt, logit_fix)),
                    "logit_sel_official": float(score_metric(yt, logit_sel, metric)),
                    "logit_sel_brier": float(brier_score(yt, logit_sel)),
                    "logit_sel_nll": _nll_binary(yt, logit_sel),
                    "logit_sel_ece": float(ece(yt, logit_sel)),
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def run_leaderboard_comparison(
    snapshot_csv: Path,
    score_paths: list[Path],
    output_csv: Path,
) -> None:
    """Compare five-seed GRiC means against the dated 2026-07-02 TDC leaderboard snapshot (Table S17)."""
    files = [f for p in score_paths for f in (sorted(p.glob("*.csv")) if p.is_dir() else [p])]
    scores = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    summary = (
        scores.groupby(["dataset", "metric", "residual_source"])["value"]
        .agg(gric_mean="mean", seed_sd="std", seeds="count")
        .reset_index()
    )
    reference = pd.read_csv(
        snapshot_csv,
        usecols=["dataset", "metric", "leaderboard_1_method", "leaderboard_1_score", "lb1_audit", "note"],
    )
    result = summary.merge(reference, on=["dataset", "metric"], how="left", validate="many_to_one")
    sign = np.where(result["metric"].isin(LOWER_IS_BETTER), -1.0, 1.0)
    result["delta_favoring_gric"] = sign * (result["gric_mean"] - result["leaderboard_1_score"])
    result["snapshot_date"] = "2026-07-02"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)


def parse_args() -> argparse.Namespace:
    """Parse CLI subcommands."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_log = sub.add_parser("kurtosis-and-log", help="Run kurtosis analysis and ln(y) refits (Fig 9, Table S15).")
    p_log.add_argument("--matched-dir", type=Path, default=RESULTS_ROOT / "matched")
    p_log.add_argument("--datasets", default=",".join(POSITIVE_SPEARMAN_ENDPOINTS))
    p_log.add_argument("--seeds", default="1:6")
    p_log.add_argument("--out-dir", type=Path, default=RESULTS_ROOT / "boundaries")

    p_lgt = sub.add_parser("logit-offset", help="Run probability clipping and LogitOffsetGRiC (Fig 10, Table S16).")
    p_lgt.add_argument("--matched-dir", type=Path, default=RESULTS_ROOT / "matched")
    p_lgt.add_argument("--datasets", default="all")
    p_lgt.add_argument("--seeds", default="1:6")
    p_lgt.add_argument("--out", type=Path, default=RESULTS_ROOT / "boundaries" / "clipping_and_logit.csv")

    p_lb = sub.add_parser("leaderboard", help="Compare GRiC against 2026-07-02 TDC leaderboard (Table S17).")
    p_lb.add_argument("--snapshot", type=Path, required=True)
    p_lb.add_argument("--scores", type=Path, nargs="+", required=True)
    p_lb.add_argument("--out", type=Path, default=RESULTS_ROOT / "boundaries" / "leaderboard.csv")

    return parser.parse_args()


def main() -> int:
    """Dispatch operating-boundary and leaderboard subcommands."""
    args = parse_args()
    if args.command == "kurtosis-and-log":
        ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
        run_kurtosis_and_log_targets(args.matched_dir, ds_list, parse_seeds(args.seeds), args.out_dir)
    elif args.command == "logit-offset":
        ds_list = (
            list(BINARY_CLASSIFICATION_ENDPOINTS)
            if args.datasets == "all"
            else parse_datasets(args.datasets)
        )
        run_clipping_and_logit_offsets(args.matched_dir, ds_list, parse_seeds(args.seeds), args.out)
    elif args.command == "leaderboard":
        run_leaderboard_comparison(args.snapshot, args.scores, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
