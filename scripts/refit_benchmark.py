#!/usr/bin/env python3
"""Train and compare the refitted GCN and reconstructed fusion models (Table 4, Tables S29 and S37)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from _experiment_shards import consolidate_shards, run_shards
from gric import DEFAULT_RIDGE_ALPHA, PROBABILITY_CLIP_EPS, closed_form_ridge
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
from recap.experiments.cotrain import HEADS as FUSION_HEADS
from recap.experiments.cotrain import run_cotrain_one
from recap.experiments.primary import score_gric
from recap.experiments.trainval import run_trainval_one
from recap.paths import RESULTS_ROOT
from recap.preprocess.manual import preprocess_manual

FUSION_ARCHITECTURES: tuple[str, ...] = ("gcn", "dmpnn", "gin", "gat")

PRIMARY_METHODS: list[str] = [
    "gnn_only",
    "manual_only",
    "manual_fixed",
    "concat_tuned",
    "avg",
    "weighted_ensemble",
    "stacking_tuned",
    "fh",
    "add",
    "mlf",
    "is",
]
TEN_METHODS_NO_FIXED_FEAT: list[str] = [m for m in PRIMARY_METHODS if m != "manual_fixed"]
SPREAD_REFERENCE: list[str] = [
    "gnn_only",
    "manual_only",
    "concat_tuned",
    "is",
]


def _score_primary_is_cell(dataset: str, seed: int, cache_version: str, matched_dir: Path | None = None) -> dict[str, object]:
    """Compute pure in-sample GRiC and fixed-penalty Feat_lambda0 test scores on a cached train+val GCN."""
    split = load_split(dataset, seed)
    y = load_labels(dataset, split).astype(np.float64)
    fit = split["split"].to_numpy() != "test"
    metric, task = metric_and_task(dataset)
    if matched_dir is not None:
        scores = pd.read_csv(matched_dir / dataset / f"seed_{seed:03d}" / "metrics.csv")
        scores = scores.set_index("method")["official"]
        return dict(dataset=dataset, seed=seed, metric=metric, task=task, n_fit=int(fit.sum()),
                    official=float(scores["residual_is"]), manual_fixed=float(scores["manual_fixed"]))
    _, _, p = load_gnn_cache(cache_version, dataset, seed, split, require_oof=False, fit_on="trainval")
    if task == "classification":
        p = np.clip(p, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
    x = preprocess_manual(load_features("all", dataset, split)[0], fit)
    corr_test = closed_form_ridge(x[fit], y[fit] - p[fit], x[~fit], alpha=DEFAULT_RIDGE_ALPHA)
    pred = apply_additive(p[~fit], corr_test.astype(np.float32), 1.0, task)
    feat_raw = closed_form_ridge(x[fit], y[fit], x[~fit], alpha=DEFAULT_RIDGE_ALPHA)
    pred_feat_fixed = (
        np.clip(feat_raw, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if task == "classification" else feat_raw
    )
    return {
        "dataset": dataset,
        "seed": seed,
        "metric": metric,
        "task": task,
        "n_fit": int(fit.sum()),
        "official": float(score_metric(y[~fit], pred, metric)),
        "manual_fixed": float(score_metric(y[~fit], pred_feat_fixed, metric)),
    }


def _complete_means(
    frame: pd.DataFrame,
    datasets: list[str],
    seeds: list[int],
    methods: list[str],
) -> pd.DataFrame:
    values = frame.set_index(["dataset", "seed", "variant"])["value"]
    expected = pd.MultiIndex.from_product([datasets, seeds, methods], names=values.index.names)
    cells = values.reindex(expected)
    if cells.isna().any():
        missing = cells.index[cells.isna()][0]
        raise ValueError(f"Missing expected endpoint/seed/method cell: {missing}")
    return cells.groupby(["dataset", "variant"]).mean().unstack()


def summarize_ten_method_ranks(
    primary_df: pd.DataFrame,
    baseline_csv: Path,
    cotrain_csvs: dict[str, Path],
    output_dir: Path,
    official_dir: Path | None = None,
) -> None:
    """Write ``primary_benchmark.csv``, ``endpoint_ranks.csv``, and ``rank_summary.csv``."""
    datasets = list(primary_df["dataset"].unique())
    seeds = list(primary_df["seed"].unique())
    scores = pd.read_csv(baseline_csv).query("protocol=='trainval' and split=='test' and block=='all'")
    tuned_methods = [m for m in TEN_METHODS_NO_FIXED_FEAT if m not in ("fh", "add", "mlf", "is")]
    table = _complete_means(scores, datasets, seeds, tuned_methods + ["recap", "recap_valtuned"])

    for head, path in cotrain_csvs.items():
        rows = pd.read_csv(path)
        rows = rows[(rows["variant"] == f"cotrain_{head}") & (rows["block"] == "all") & (rows["split"] == "test")]
        if "seed" in rows.columns:
            table[head] = _complete_means(rows, datasets, seeds, [f"cotrain_{head}"]).iloc[:, 0]
        else:
            chosen = rows.set_index("dataset").reindex(table.index)
            if set(seeds) != set(range(1, 6)) or not chosen["n"].eq(5).all():
                raise ValueError("Supply raw per-seed co-training scores when evaluating a seed subset.")
            table[head] = chosen["mean"]

    table["manual_fixed"] = primary_df.groupby("dataset")["manual_fixed"].mean()
    table["is"] = primary_df.groupby("dataset")["official"].mean()
    methods = PRIMARY_METHODS.copy()
    if official_dir is not None:
        for name in ("fhgnn", "mlfgnn"):
            rows = pd.read_csv(official_dir / f"official_{name}_22_5seeds_tv_refit.csv")
            method = "official_" + name
            cells = rows.rename(columns={name + "_tv_score": "value"}).assign(variant=method)
            table[method] = _complete_means(cells, datasets, list(range(5)), [method])[method]
            methods.insert(-1, method)
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("Non-finite score in the refitting benchmark.")
    table["is_seed_sd"] = primary_df.groupby("dataset")["official"].std()
    table = table.join(primary_df.groupby("dataset")[["metric", "task", "n_fit"]].first())

    def _rank_df_tol(df: pd.DataFrame, tol: float = 1e-12) -> pd.DataFrame:
        arr = df.to_numpy(dtype=float)
        out = np.empty_like(arr)
        for i, row in enumerate(arr):
            order = np.argsort(-row, kind="mergesort")
            s_row = row[order]
            m = len(s_row)
            rks = np.empty(m, dtype=float)
            st = 0
            while st < m:
                ed = st + 1
                while ed < m and abs(s_row[ed] - s_row[st]) <= tol:
                    ed += 1
                rks[st:ed] = 0.5 * ((st + 1) + ed)
                st = ed
            inv = np.empty(m, dtype=int)
            inv[order] = np.arange(m)
            out[i] = rks[inv]
        return pd.DataFrame(out, index=df.index, columns=df.columns)

    sign = np.where(table["metric"] == "mae", -1.0, 1.0)
    ranks = _rank_df_tol(table[methods].mul(sign, axis=0), tol=1e-12)
    ten_ranks = _rank_df_tol(table[TEN_METHODS_NO_FIXED_FEAT].mul(sign, axis=0), tol=1e-12)
    oof_ranks = _rank_df_tol(
        table[methods].assign(**{"is": table["recap"]}).mul(sign, axis=0),
        tol=1e-12,
    )
    table["rank_is"] = ranks["is"]
    table["rank_is_10method"] = ten_ranks["is"]
    table["rank_oof"] = oof_ranks["is"]

    spread = table[SPREAD_REFERENCE].std(axis=1).replace(0.0, np.nan)
    oof_spread = table[["gnn_only", "manual_only", "concat_tuned", "recap", "recap_valtuned"]].std(axis=1).replace(0.0, np.nan)
    table["gap_is"] = (table["is"] - table["concat_tuned"]) * sign / spread
    table["gap_oof"] = (table["recap"] - table["concat_tuned"]) * sign / oof_spread

    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "primary_benchmark.csv")
    ranks.to_csv(output_dir / "endpoint_ranks.csv")

    rank_rows: list[dict[str, object]] = []
    cohorts = (
        ("all", table.index),
        ("small", table.index[table["n_fit"] < 1000]),
        ("large", table.index[table["n_fit"] >= 1000]),
    )
    for group_name, subset in cohorts:
        for method in methods:
            rank_rows.append(
                {
                    "group": group_name,
                    "method": method,
                    "n": int(len(subset)),
                    "mean_rank": float(ranks.loc[subset, method].mean()),
                    "ten_method_mean_rank": (
                        float(ten_ranks.loc[subset, method].mean()) if method in TEN_METHODS_NO_FIXED_FEAT else np.nan
                    ),
                    "oof_context_mean_rank": float(oof_ranks.loc[subset, method].mean()),
                }
            )
    pd.DataFrame(rank_rows).to_csv(output_dir / "rank_summary.csv", index=False)

    corr_rows: list[dict[str, object]] = []
    for group_name, sub_df in (("all", table), *table.groupby("task")):
        if len(sub_df) > 1:
            for key in ("is", "oof"):
                res = spearmanr(sub_df["n_fit"], sub_df[f"gap_{key}"])
                corr_rows.append(
                    {
                        "group": group_name,
                        "method": key,
                        "n": int(len(sub_df)),
                        "spearman": float(res.statistic),
                        "p": float(res.pvalue),
                    }
                )
    pd.DataFrame(corr_rows).to_csv(output_dir / "size_association.csv", index=False)


def parse_args() -> argparse.Namespace:
    """Parse CLI subcommands."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gric = sub.add_parser("score-gric", help="Score GRiC on cached train+val GCNs.")
    p_gric.add_argument("--datasets", default="all")
    p_gric.add_argument("--seeds", default="1:6")
    p_gric.add_argument("--cache-version", default="gcn_tv")
    p_gric.add_argument("--residual-source", default="is", choices=("is", "oof"))
    p_gric.add_argument("--out-name", default=None)

    p_base = sub.add_parser("score-baselines", help="Score validation-tuned linear baselines.")
    p_base.add_argument("--datasets", default="all")
    p_base.add_argument("--seeds", default="1:6")
    p_base.add_argument("--sel-cache", default="gcn")
    p_base.add_argument("--tv-cache", default="gcn_tv")
    p_base.add_argument("--residual-source", default="is", choices=("is", "oof"))
    p_base.add_argument("--out-name", default=None)

    p_fus = sub.add_parser("train-fusion", help="Train reconstructed co-trained fusion baselines.")
    p_fus.add_argument("--datasets", default="all")
    p_fus.add_argument("--seeds", default="1:6")
    p_fus.add_argument("--architecture", default="dmpnn", choices=FUSION_ARCHITECTURES)
    p_fus.add_argument("--heads", default=",".join(FUSION_HEADS))
    p_fus.add_argument("--device", default="cuda:0")
    p_fus.add_argument("--epochs", type=int, default=50)
    p_fus.add_argument("--out-name", default=None)

    p_cons = sub.add_parser("consolidate", help="Consolidate shard directories into tables/.")
    p_cons.add_argument("experiments", nargs="+")

    p_rank = sub.add_parser("summarize-ranks", help="Compute ranks for 11 methods or all 13 with --official-dir.")
    p_rank.add_argument("--datasets", default="all")
    p_rank.add_argument("--seeds", default="1:6")
    p_rank.add_argument("--cache", default="gcn_tv")
    p_rank.add_argument("--matched-dir", type=Path, help="Use fit-matched metrics for GRiC and fixed descriptor ridge.")
    p_rank.add_argument("--official-dir", type=Path, help="Include official FH-GNN and MLFGNN 80%% refit CSVs.")
    p_rank.add_argument("--baseline", type=Path, default=None)
    p_rank.add_argument("--fh", type=Path, default=None)
    p_rank.add_argument("--add", type=Path, default=None)
    p_rank.add_argument("--mlf", type=Path, default=None)
    p_rank.add_argument("--out", type=Path, default=RESULTS_ROOT / "primary_ranks")

    return parser.parse_args()


def main() -> int:
    """Dispatch primary benchmark subcommands."""
    args = parse_args()
    if args.command == "score-gric":
        out_name = args.out_name or f"primary_{args.residual_source}"
        settings = {
            "experiment": "primary",
            "cache_version": args.cache_version,
            "residual_source": args.residual_source,
        }
        run_shards(
            RESULTS_ROOT / out_name,
            parse_datasets(args.datasets),
            parse_seeds(args.seeds),
            settings,
            lambda d, s: [
                score_gric(
                    d,
                    s,
                    cache_version=args.cache_version,
                    residual_source=args.residual_source,
                )
            ],
        )
    elif args.command == "score-baselines":
        out_name = args.out_name or f"trainval_{args.residual_source}"
        settings = {
            "experiment": "trainval",
            "sel_cache": args.sel_cache,
            "tv_cache": args.tv_cache,
            "residual_source": args.residual_source,
        }
        run_shards(
            RESULTS_ROOT / out_name,
            parse_datasets(args.datasets),
            parse_seeds(args.seeds),
            settings,
            lambda d, s: run_trainval_one(
                d,
                s,
                sel_cache=args.sel_cache,
                tv_cache=args.tv_cache,
                residual_source=args.residual_source,
            ),
        )
    elif args.command == "train-fusion":
        heads = tuple(h.strip() for h in args.heads.split(",") if h.strip())
        out_name = args.out_name or f"cotrain_{args.architecture}"
        settings = {
            "experiment": "cotrain",
            "architecture": args.architecture,
            "heads": sorted(heads),
            "epochs": args.epochs,
        }
        run_shards(
            RESULTS_ROOT / out_name,
            parse_datasets(args.datasets),
            parse_seeds(args.seeds),
            settings,
            lambda d, s: run_cotrain_one(
                d,
                s,
                heads=heads,
                epochs=args.epochs,
                device=args.device,
                architecture=args.architecture,
            ),
        )
    elif args.command == "consolidate":
        for exp in args.experiments:
            full_p, sum_p = consolidate_shards(exp)
            print(f"Consolidated {exp} -> {full_p.name}, {sum_p.name}", flush=True)
    elif args.command == "summarize-ranks":
        companion = [args.baseline, args.fh, args.add, args.mlf]
        if (any(companion) or args.official_dir) and not all(companion):
            raise SystemExit("Provide --baseline, --fh, --add, and --mlf together for the refitting benchmark.")
        rows = [
            _score_primary_is_cell(ds, seed, args.cache, args.matched_dir)
            for ds in parse_datasets(args.datasets)
            for seed in parse_seeds(args.seeds)
        ]
        args.out.mkdir(parents=True, exist_ok=True)
        primary_df = pd.DataFrame(rows)
        primary_df.to_csv(args.out / "primary_is_seeds.csv", index=False)
        if args.baseline is not None:
            summarize_ten_method_ranks(
                primary_df,
                args.baseline,
                {"fh": args.fh, "add": args.add, "mlf": args.mlf},
                args.out,
                args.official_dir,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
