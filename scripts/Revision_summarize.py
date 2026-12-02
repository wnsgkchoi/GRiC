#!/usr/bin/env python
"""Summarize Revision_matched.py outputs: validation penalty selection and paired test intervals.

The default is the 22-endpoint, five-seed analysis. Providing fewer endpoints
changes the population in the leave-one-endpoint-out calculation. With just one
endpoint, only its validation regret and bootstrap are reported.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from Revision_matched import GRID, PENALTY
from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import metric_and_task
from recap.eval.metrics import aligned, score_metric
from recap.paths import RESULTS_ROOT

MODELS = ("residual_is", "gnn_only", "manual_fixed", "concat_fixed",
          "stacking_fixed", "stacking_is", "residual_fixed")
LOEO = ("residual_is", "residual", "manual", "concat", "stacking")


def penalty_choices(curves):
    choices, regrets = [], []
    for op in LOEO:
        block = curves[curves.operator == op].sort_values("alpha")
        v = block.groupby(["dataset", "alpha"]).val_aligned.mean().unstack()[list(GRID)]
        if v.isna().any().any():
            raise ValueError(f"Incomplete validation grid for {op}")
        span = (v.max(axis=1) - v.min(axis=1)).replace(0, np.nan)
        regret = v.rsub(v.max(axis=1), axis=0).div(span, axis=0).fillna(0.)
        for alpha, r in regret.mean().items():
            regrets.append(dict(operator=op, penalty=alpha, regret=r))
        for ds, path in block.groupby("dataset"):
            selected = path.loc[path.groupby("seed").val_aligned.idxmax()].set_index("seed")
            fixed = path[path.alpha == PENALTY].set_index("seed")
            difference = (fixed.test_value - selected.test_value).mean()
            holdout = regret.drop(ds)
            choices.append(dict(operator=op, dataset=ds,
                                loeo=holdout.mean().idxmin() if len(holdout) else np.nan,
                                fixed_minus_selected=aligned(difference, path.metric.iloc[0])))
    return pd.DataFrame(choices), pd.DataFrame(regrets)


def canonical_groups(drugs, y, task):
    groups = {}
    for i, drug in enumerate(drugs):
        mol = Chem.MolFromSmiles(str(drug))
        key = ("canonical", Chem.MolToSmiles(mol)) if mol is not None else ("invalid", str(drug))
        groups.setdefault(key, []).append(i)
    members = [np.asarray(g, dtype=int) for g in groups.values()]
    strata = {}
    for j, rows in enumerate(members):
        levels = np.unique(y[rows])
        profile = "all" if task == "regression" else ("mixed" if len(levels) > 1 else levels[0])
        strata.setdefault(profile, []).append(j)
    return members, strata


def paired_intervals(root, ds, seeds, resamples):
    metric, task = metric_and_task(ds)
    labels, keys, drugs, scores = None, None, None, []
    for seed in seeds:
        file = root / ds / f"seed_{seed:03d}" / "pairs.npz"
        with np.load(file, allow_pickle=False) as a:
            rows = pd.MultiIndex.from_arrays([a["source"], a["source_row_id"]])
            if not rows.is_unique:
                raise ValueError(f"Duplicate test row keys in {file}")
            if labels is None:
                keys, labels, drugs = rows, a["y"].astype(float), a["drug"]
            order = rows.get_indexer(keys)
            if (len(rows) != len(keys) or (order < 0).any() or not np.array_equal(a["y"][order], labels)
                    or not np.array_equal(a["drug"][order], drugs)):
                raise ValueError(f"Test rows, labels or molecules differ across seeds: {file}")
            scores.append(np.stack([a[method][order].astype(float) for method in MODELS]))
    def differences(indices):
        points = np.array([[score_metric(labels[indices], p[indices], metric) for p in seed] for seed in scores])
        return points, aligned(points[:, :1] - points[:, 1:], metric)
    points, point_diff = differences(np.arange(len(labels)))
    clusters, strata = canonical_groups(drugs, labels, task)
    rng = np.random.default_rng(20261107)
    draws = []
    for _ in range(resamples):
        chosen = [rng.choice(ids, size=len(ids), replace=True) for ids in strata.values()]
        indices = np.concatenate([clusters[i] for ids in chosen for i in ids])
        draws.append(differences(indices)[1].mean(axis=0))
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    rows = []
    for j, method in enumerate(MODELS[1:]):
        rows.append(dict(dataset=ds, metric=metric, task=task, left=MODELS[0], right=method,
                         paired_mean=point_diff[:, j].mean(), paired_seed_sd=point_diff[:, j].std(ddof=1)
                         if len(seeds)>1 else np.nan, ci_lower=lo[j], ci_upper=hi[j],
                         left_mean=points[:, 0].mean(), right_mean=points[:, j+1].mean(),
                         n_clusters=len(clusters), n_seeds=len(seeds), resamples=resamples))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=RESULTS_ROOT / "revision_matched")
    p.add_argument("--out", type=Path, default=RESULTS_ROOT / "revision_summary")
    p.add_argument("--datasets", default="all")
    p.add_argument("--seeds", default="1:6")
    p.add_argument("--resamples", type=int, default=1000)
    args = p.parse_args()
    if args.resamples < 1:
        p.error("--resamples must be at least 1")
    ds_names, seeds = parse_datasets(args.datasets), parse_seeds(args.seeds)
    curves, metrics, intervals = [], [], []
    for ds in ds_names:
        for seed in seeds:
            cell = args.input / ds / f"seed_{seed:03d}"
            curves.append(pd.read_csv(cell / "curves.csv"))
            metrics.append(pd.read_csv(cell / "metrics.csv"))
        intervals.extend(paired_intervals(args.input, ds, seeds, args.resamples))
    choices, regrets = penalty_choices(pd.concat(curves, ignore_index=True))
    args.out.mkdir(parents=True, exist_ok=True)
    choices.to_csv(args.out / "penalty_choices.csv", index=False)
    regrets.to_csv(args.out / "validation_regret.csv", index=False)
    pd.DataFrame(intervals).to_csv(args.out / "paired_effects.csv", index=False)
    all_metrics = pd.concat(metrics, ignore_index=True)
    all_metrics.to_csv(args.out / "matched_metrics.csv", index=False)
    endpoint_means = all_metrics.drop(columns="seed").groupby(["dataset", "task", "method"]).mean(numeric_only=True)
    endpoint_means.to_csv(args.out / "endpoint_means.csv")
    # Each assay gets one vote. Only within-task diagnostics share a measurement scale;
    # MAE, RMSE and the mixed official score remain in the endpoint-level output.
    summary = endpoint_means.drop(columns=["official", "mae", "rmse"], errors="ignore")
    summary.groupby(["task", "method"]).agg(["mean", "median", "std", "count"]).to_csv(args.out / "metric_summary.csv")


if __name__ == "__main__":
    main()
