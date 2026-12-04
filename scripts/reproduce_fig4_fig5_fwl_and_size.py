#!/usr/bin/env python3
"""Reproduce FWL variance decomposition, alignment, binary retention, and subsampling curves.

Manuscript coverage:
    - Main Figure 4a-c & Supplementary Table S4: Ex-post Frisch-Waugh-Lovell (FWL)
      variance ratio Var(p_perp)/Var(p), gamma*, and validation-selected gamma_val.
    - Main Figure 5a,b: Cross-endpoint size association and within-endpoint nested
      subsampling curves down to n=100 across six diagnostic TDC tasks.
    - Supplementary Figure S1: Per-molecule signed squared-error alignment 2*E[e*g] - E[g^2].
    - Supplementary Figure S2: Retained binary GCN decisions across thresholds t in {0.3, 0.5, 0.7}.

Subcommands:
    fwl         Compute FWL variance ratios and ex-post gamma* (Figure 4, Table S4).
    alignment   Compute signed squared-error alignment 2*E[e*g] - E[g^2] (Figure S1).
    retention   Compute threshold-sensitive binary decision retention (Figure S2).
    subsampling Run nested within-assay subsampling curves down to n=100 (Figure 5b).

Example:
    python scripts/reproduce_fig4_fig5_fwl_and_size.py fwl --matched-dir results/matched
    python scripts/reproduce_fig4_fig5_fwl_and_size.py alignment --matched-dir results/matched
    python scripts/reproduce_fig4_fig5_fwl_and_size.py retention --matched-dir results/matched
    python scripts/reproduce_fig4_fig5_fwl_and_size.py subsampling --out results/subsampling
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gric import (
    DEFAULT_RIDGE_ALPHA,
    PROBABILITY_CLIP_EPS,
    closed_form_ridge,
    closed_form_ridge_weights,
    fwl_decomposition,
)
from recap.correction.residual import apply_additive
from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.eval.metrics import aligned, score_metric
from recap.paths import RESULTS_ROOT
from recap.preprocess.manual import preprocess_encoder, preprocess_manual
from reproduce_tab3_matched_and_penalties import (
    evaluate_readout_grid,
    load_aligned_gcn_cache,
    resolve_cache_path,
    train_fresh_gcn,
)

VAL_GAMMA_GRID: np.ndarray = np.round(np.linspace(0.0, 1.0, 21), 2)
SUBSAMPLING_DATASETS: tuple[str, ...] = (
    "dili",
    "cyp2c9_substrate_carbonmangels",
    "ames",
    "half_life_obach",
    "vdss_lombardo",
    "solubility_aqsoldb",
)
SUBSAMPLING_SIZES: tuple[int | str, ...] = (100, 200, 400, 800, 1600, "full")
BINARY_ENDPOINTS: tuple[str, ...] = (
    "ames",
    "bbb_martins",
    "bioavailability_ma",
    "cyp3a4_substrate_carbonmangels",
    "dili",
    "hia_hou",
    "pgp_broccatelli",
    "herg",
    "cyp2c9_veith",
    "cyp2c9_substrate_carbonmangels",
    "cyp2d6_veith",
    "cyp2d6_substrate_carbonmangels",
    "cyp3a4_veith",
)


def run_fwl_audit(
    matched_dir: Path,
    output_csv: Path,
    datasets: list[str] | None = None,
    seeds: list[int] | None = None,
) -> None:
    """Compute FWL variance ratios, ex-post gamma*, and validation gamma_val (Figure 4, Table S4)."""
    roots = [matched_dir / k for k in ("part1", "part2") if (matched_dir / k).is_dir()] or [matched_dir]
    cells = {
        p.name: p
        for r in roots
        for p in sorted(r.iterdir())
        if p.is_dir()
    }
    ds_iter = sorted(cells) if datasets is None else [d for d in datasets if d in cells]
    seed_iter = list(range(1, 6)) if seeds is None else seeds
    key = ["source", "source_row_id"]
    rows: list[dict[str, object]] = []

    for ds in ds_iter:
        metric, task = metric_and_task(ds)
        clf = task == "classification"
        for seed in seed_iter:
            sp = load_split(ds, seed).sort_values(key).reset_index(drop=True)
            y = load_labels(ds, sp).astype(np.float64)
            raw = load_features("all", ds, sp)[0]
            tr = (sp["split"] == "train").to_numpy()
            va = (sp["split"] == "valid").to_numpy()
            te = (sp["split"] == "test").to_numpy()
            tv = tr | va

            folder = cells[ds] / f"seed_{seed:03d}"
            with np.load(folder / "gnn_train.npz", allow_pickle=True) as z:
                s_tr = pd.DataFrame({k: z[k] for k in key}).assign(pos=np.arange(len(y)))
                p_tr = z["pred"][sp[key].merge(s_tr, validate="one_to_one")["pos"].to_numpy()].astype(np.float64)
            with np.load(folder / "gnn_trainval.npz", allow_pickle=True) as z:
                s_tv = pd.DataFrame({k: z[k] for k in key}).assign(pos=np.arange(len(y)))
                p_tv = z["pred"][sp[key].merge(s_tv, validate="one_to_one")["pos"].to_numpy()].astype(np.float64)
            if clf:
                p_tr = np.clip(p_tr, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                p_tv = np.clip(p_tv, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)

            x_tr = preprocess_manual(raw, tr).astype(np.float64)
            r_va = closed_form_ridge(x_tr[tr], np.column_stack((y[tr], p_tr[tr])), x_tr[va], alpha=DEFAULT_RIDGE_ALPHA)
            ry_va, rp_va = r_va[:, 0], r_va[:, 1]
            best_g, best_sc = 1.0, -np.inf
            for gv in VAL_GAMMA_GRID:
                pred_va = apply_additive(gv * p_tr[va], (ry_va - gv * rp_va).astype(np.float32), 1.0, task)
                sc = aligned(float(score_metric(y[va], pred_va, metric)), metric)
                if sc > best_sc + 1e-12:
                    best_sc, best_g = sc, float(gv)

            x_tv = preprocess_manual(raw, tv).astype(np.float64)
            fwl = fwl_decomposition(
                x_tv[tv], y[tv], p_tv[tv], x_tv[te], y[te], p_tv[te], alpha=DEFAULT_RIDGE_ALPHA
            )
            yt = y[te]

            def eval_gamma(gv: float) -> tuple[float, float]:
                raw_pred = fwl.r_y + gv * fwl.p_perp
                fin = np.clip(raw_pred, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if clf else raw_pred
                off = float(score_metric(yt, fin, metric))
                loss = float(np.mean((yt - fin) ** 2)) if clf else float(np.mean(np.abs(yt - fin)))
                return off, loss

            off_feat, loss_feat = eval_gamma(0.0)
            off_gric, loss_gric = eval_gamma(1.0)
            off_gval, loss_gval = eval_gamma(best_g)
            off_g05, loss_g05 = eval_gamma(0.5)

            rows.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "task": task,
                    "metric": metric,
                    "n_fit": int(tv.sum()),
                    "var_p": fwl.var_p,
                    "var_p_perp": fwl.var_p_perp,
                    "orth_var_frac": fwl.residualized_variance_ratio,
                    "gamma_star": fwl.gamma_star,
                    "gamma_val": best_g,
                    "mse_feat_raw": fwl.mse_feature_only,
                    "mse_gric_raw": fwl.mse_gric,
                    "off_feat": off_feat,
                    "off_gric": off_gric,
                    "off_gval": off_gval,
                    "off_g05": off_g05,
                    "loss_feat": loss_feat,
                    "loss_gric": loss_gric,
                    "loss_gval": loss_gval,
                    "loss_g05": loss_g05,
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def run_signed_alignment(matched_dir: Path, datasets: list[str], seeds: list[int], output_csv: Path) -> None:
    """Compute signed squared-error alignment 2*E[e*g] - E[g^2] before clipping (Figure S1)."""
    key = ["source", "source_row_id"]
    rows: list[dict[str, object]] = []
    for ds in datasets:
        _, task = metric_and_task(ds)
        clf = task == "classification"
        split = load_split(ds, seeds[0]).sort_values(key).reset_index(drop=True)
        fit = (split["source"] == "train_val").to_numpy()
        y = load_labels(ds, split).astype(np.float64)
        yf, yt = y[fit], y[~fit]
        x = preprocess_manual(load_features("all", ds, split)[0], fit).astype(np.float64)
        xf, xt = x[fit], x[~fit]

        preds_all = []
        for seed in seeds:
            npz_path = resolve_cache_path(matched_dir, Path(ds) / f"seed_{seed:03d}" / "gnn_trainval.npz")
            with np.load(npz_path, allow_pickle=False) as z:
                saved = pd.MultiIndex.from_arrays([z[k] for k in key])
                order = saved.get_indexer(pd.MultiIndex.from_frame(split[key]))
                p = z["pred"][order].astype(np.float64)
            preds_all.append(np.clip(p, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if clf else p)

        p_mat = np.column_stack(preds_all)
        pf, pt = p_mat[fit], p_mat[~fit]
        weights, intercept = closed_form_ridge_weights(xf, yf[:, None] - pf, alpha=DEFAULT_RIDGE_ALPHA)
        corr = xt @ weights + intercept
        for j, seed in enumerate(seeds):
            p_col, c_col = pt[:, j], corr[:, j]
            benefit = float(2.0 * np.mean((yt - p_col) * c_col))
            cost = float(np.mean(c_col * c_col))
            denom = float(np.var(p_col))
            slope = float(np.mean((p_col - p_col.mean()) * (p_col + c_col)) / denom) if denom else np.nan
            clip_frac = (
                float(np.mean((p_col + c_col < PROBABILITY_CLIP_EPS) | (p_col + c_col > 1.0 - PROBABILITY_CLIP_EPS)))
                if clf
                else np.nan
            )
            rows.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "alignment": benefit,
                    "correction_square": cost,
                    "raw_gain": benefit - cost,
                    "effective_slope": slope,
                    "clip_fraction": clip_frac,
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def _murcko_group(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid test SMILES: {smiles!r}")
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or f"acyclic:{Chem.MolToSmiles(mol)}"


def run_binary_retention(
    matched_dir: Path,
    datasets: list[str],
    seeds: list[int],
    draws: int,
    output_csv: Path,
) -> None:
    """Compute binary GCN decision retention across thresholds t in {0.3, 0.5, 0.7} (Figure S2)."""
    rng = np.random.default_rng(20261125)
    keys = (
        "source_row_id",
        "drug",
        "y",
        "gnn_only",
        "manual_tuned",
        "concat_tuned",
        "stacking_tuned",
        "residual_is",
    )
    retention_rows: list[dict[str, object]] = []
    for ds in BINARY_ENDPOINTS:
        if ds not in datasets:
            continue
        frames = []
        for seed in seeds:
            pair_path = resolve_cache_path(matched_dir, Path(ds) / f"seed_{seed:03d}" / "pairs.npz")
            with np.load(pair_path, allow_pickle=False) as saved:
                frame = pd.DataFrame({k: saved[k] for k in keys}).set_index("source_row_id", verify_integrity=True).sort_index()
            frames.append(frame)

        y = frames[0]["y"].to_numpy()
        mols = frames[0]["drug"]
        scaffolds = mols.map({s: _murcko_group(s) for s in mols.unique()})
        groups, ix = np.unique(scaffolds.to_numpy(), return_inverse=True)
        n_groups = len(groups)
        boot = rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), draws)
        scores = {
            k: np.column_stack([f[k] for f in frames])
            for k in ("gnn_only", "manual_tuned", "residual_is", "concat_tuned", "stacking_tuned")
        }
        for threshold in (0.3, 0.5, 0.7):
            eligible = ((scores["gnn_only"] >= threshold) == y[:, None]) & (
                (scores["manual_tuned"] >= threshold) != y[:, None]
            )
            counts = np.bincount(ix, weights=eligible.sum(axis=1), minlength=n_groups)
            denom = boot @ counts
            for method in ("residual_is", "concat_tuned", "stacking_tuned"):
                correct = (scores[method] >= threshold) == y[:, None]
                hits = np.bincount(ix, weights=(eligible & correct).sum(axis=1), minlength=n_groups)
                valid = denom > 0
                lo, hi = (
                    np.quantile((boot @ hits)[valid] / denom[valid], [0.025, 0.975])
                    if valid.any()
                    else (np.nan, np.nan)
                )
                retention_rows.append(
                    {
                        "dataset": ds,
                        "threshold": threshold,
                        "method": method,
                        "eligible_seed_rows": int(counts.sum()),
                        "retained_seed_rows": int(hits.sum()),
                        "eligible_scaffolds": int((counts > 0).sum()),
                        "fraction": float(hits.sum() / counts.sum()) if counts.sum() else np.nan,
                        "ci_low": float(lo),
                        "ci_high": float(hi),
                    }
                )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(retention_rows).to_csv(output_csv, index=False)


def _nested_prefix_order(indices: np.ndarray, labels: np.ndarray, task: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx_arr = np.asarray(indices, dtype=int)
    if task != "classification":
        return rng.permutation(idx_arr)
    classes, counts = np.unique(labels[idx_arr], return_counts=True)
    queues = [rng.permutation(idx_arr[labels[idx_arr] == c]) for c in classes]
    used = np.zeros(len(classes), dtype=int)
    order = []
    for step in range(len(idx_arr)):
        deficit = (step + 1) * counts / len(idx_arr) - used
        deficit[used == counts] = -np.inf
        cls_i = int(np.argmax(deficit))
        order.append(int(queues[cls_i][used[cls_i]]))
        used[cls_i] += 1
    return np.asarray(order, dtype=int)


def run_subsampling_curves(
    datasets: tuple[str, ...],
    seeds: list[int],
    sizes: tuple[int | str, ...],
    output_dir: Path,
    cache_root: Path | None,
) -> None:
    """Run nested within-endpoint fitting-size curves down to n=100 (Figure 5b)."""
    rows: list[dict[str, object]] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for ds in datasets:
        metric, task = metric_and_task(ds)
        for seed in seeds:
            split = load_split(ds, seed)
            labels = load_labels(ds, split)
            membership = split["split"].to_numpy()
            tr = _nested_prefix_order(np.flatnonzero(membership == "train"), labels, task, seed)
            va = _nested_prefix_order(np.flatnonzero(membership == "valid"), labels, task, seed + 100000)
            te = np.flatnonzero(membership == "test")
            total = len(tr) + len(va)
            budgets = sorted(
                {
                    total if str(n) == "full" else int(n)
                    for n in sizes
                    if str(n) == "full" or 0 < int(n) <= total
                }
            )
            for n in budgets:
                nt = int(np.floor(n * len(tr) / total + 0.5))
                sel_tr, sel_va = tr[:nt], va[: n - nt]
                if len(sel_tr) < 3 or not len(sel_va):
                    continue
                if task == "classification":
                    ok = True
                    for idx_chk, min_cnt in ((sel_tr, 3), (sel_va, 1), (te, 1)):
                        cnts = np.bincount(labels[idx_chk].astype(int), minlength=2)
                        if len(cnts) != 2 or np.min(cnts) < min_cnt:
                            ok = False
                            break
                    if not ok:
                        continue
                chosen = np.r_[sel_tr, sel_va, te]
                subset = split.iloc[chosen].reset_index(drop=True)
                y_sub = labels[chosen]
                fit_mask = subset["split"].to_numpy() != "test"
                rel_path = Path(ds) / f"seed_{seed:03d}" / f"n_{n}" / "gnn_trainval.npz"
                if cache_root is not None:
                    gnn_tup = load_aligned_gcn_cache(
                        resolve_cache_path(cache_root, rel_path), subset, y_sub, fit_mask
                    )
                else:
                    gnn_tup = train_fresh_gcn(
                        subset, y_sub, ds, seed, task, "trainval", output_dir / rel_path
                    )
                raw = load_features("all", ds, subset)[0]
                preds, _, _ = evaluate_readout_grid(
                    gnn_tup,
                    raw,
                    y_sub,
                    fit_mask,
                    ~fit_mask,
                    task,
                    (DEFAULT_RIDGE_ALPHA,),
                    ("residual", "residual_is"),
                )
                x_concat = np.column_stack(
                    (preprocess_encoder(gnn_tup[0], fit_mask), preprocess_manual(raw, fit_mask))
                )
                pred_concat = (
                    Ridge(alpha=DEFAULT_RIDGE_ALPHA)
                    .fit(x_concat[fit_mask], y_sub[fit_mask])
                    .predict(x_concat[~fit_mask])
                    .astype(np.float32)
                )
                if task == "classification":
                    pred_concat = np.clip(pred_concat, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                concat_sc = float(score_metric(y_sub[~fit_mask].astype(np.float64), pred_concat, metric))
                rec: dict[str, object] = {
                    "dataset": ds,
                    "seed": seed,
                    "n": n,
                    "task": task,
                    "metric": metric,
                    "concat_fixed": concat_sc,
                }
                for op, col_name in (("residual", "oof"), ("residual_is", "is")):
                    sc = float(score_metric(y_sub[~fit_mask].astype(np.float64), preds[op][:, 0], metric))
                    rec[col_name] = sc
                    rec[f"{col_name}_gain"] = float(aligned(sc - concat_sc, metric))
                rows.append(rec)

    all_cells = pd.DataFrame(rows)
    all_cells.to_csv(output_dir / "learning_curve.csv", index=False)


def parse_args() -> argparse.Namespace:
    """Parse CLI subcommands."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fwl = sub.add_parser("fwl", help="Compute FWL variance ratios and gamma* (Figure 4, Table S4).")
    p_fwl.add_argument("--matched-dir", type=Path, default=RESULTS_ROOT / "matched")
    p_fwl.add_argument("--datasets", default="all")
    p_fwl.add_argument("--seeds", default="1:6")
    p_fwl.add_argument("--out", type=Path, default=RESULTS_ROOT / "fwl" / "fwl_decomposition.csv")

    p_aln = sub.add_parser("alignment", help="Compute signed alignment 2*E[e*g]-E[g^2] (Figure S1).")
    p_aln.add_argument("--matched-dir", type=Path, default=RESULTS_ROOT / "matched")
    p_aln.add_argument("--datasets", default="all")
    p_aln.add_argument("--seeds", default="1:6")
    p_aln.add_argument("--out", type=Path, default=RESULTS_ROOT / "fwl" / "alignment.csv")

    p_ret = sub.add_parser("retention", help="Compute binary decision retention across thresholds (Figure S2).")
    p_ret.add_argument("--matched-dir", type=Path, default=RESULTS_ROOT / "matched")
    p_ret.add_argument("--datasets", default="all")
    p_ret.add_argument("--seeds", default="1:6")
    p_ret.add_argument("--draws", type=int, default=3000)
    p_ret.add_argument("--out", type=Path, default=RESULTS_ROOT / "fwl" / "retention.csv")

    p_sub = sub.add_parser("subsampling", help="Run within-endpoint subsampling curves (Figure 5b).")
    p_sub.add_argument("--datasets", nargs="+", choices=SUBSAMPLING_DATASETS, default=SUBSAMPLING_DATASETS)
    p_sub.add_argument("--seeds", default="1:6")
    p_sub.add_argument("--sizes", nargs="+", default=SUBSAMPLING_SIZES)
    p_sub.add_argument("--out", type=Path, default=RESULTS_ROOT / "subsampling")
    p_sub.add_argument("--cache-root", type=Path, default=None)

    return parser.parse_args()


def main() -> int:
    """Dispatch FWL, alignment, retention, and subsampling subcommands."""
    args = parse_args()
    if args.command == "fwl":
        ds_arg = None if args.datasets == "all" else parse_datasets(args.datasets)
        run_fwl_audit(args.matched_dir, args.out, datasets=ds_arg, seeds=parse_seeds(args.seeds))
    elif args.command == "alignment":
        run_signed_alignment(
            args.matched_dir,
            parse_datasets(args.datasets),
            parse_seeds(args.seeds),
            args.out,
        )
    elif args.command == "retention":
        ds_list = list(BINARY_ENDPOINTS) if args.datasets == "all" else parse_datasets(args.datasets)
        run_binary_retention(args.matched_dir, ds_list, parse_seeds(args.seeds), args.draws, args.out)
    elif args.command == "subsampling":
        run_subsampling_curves(
            tuple(args.datasets),
            parse_seeds(args.seeds),
            tuple(args.sizes),
            args.out,
            args.cache_root,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
