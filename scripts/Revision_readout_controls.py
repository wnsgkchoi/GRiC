#!/usr/bin/env python
"""Reproduce the fixed-GCN joint-input and averaging comparisons in Tables S10–S11.

Use the fresh train and trainval caches produced by Revision_matched.py.
The historical GRiC comparator uses out-of-fold residuals. Penalty and mixture
weight selection use validation scores; the chosen readouts are refitted using
train plus validation. The weight column gives the fraction on the feature
predictor. These experiments keep the graph model and its two caches fixed.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from Revision_matched import GRID, PENALTY, cache_path, load_cache
from recap.correction.residual import CLIP_EPS, apply_additive
from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.eval.metrics import aligned, score_metric
from recap.paths import RESULTS_ROOT
from recap.preprocess.manual import preprocess_encoder, preprocess_manual

FORM_WEIGHTS = {"residual": (None,), "joint_residual": (None,), "convex_half": (.5,),
                "convex_selected": tuple(i / 10 for i in range(11))}


def make_context(gnn, features, labels, fit, assess, task):
    hidden, oof, base = gnn
    if task == "classification":
        oof = np.clip(oof, CLIP_EPS, 1 - CLIP_EPS)
        base = np.clip(base, CLIP_EPS, 1 - CLIP_EPS)
    manual = preprocess_manual(features, fit)
    joint = np.column_stack((preprocess_encoder(hidden, fit), manual))
    return manual, joint, labels[fit].astype(np.float64), oof[fit], base[assess], fit, assess


def components(context, alpha, task):
    manual, joint, y, oof, base, fit, assess = context
    predictions = {}
    for name, inputs, target in (("manual", manual, y), ("residual", manual, y - oof),
                                 ("joint_residual", joint, y - oof)):
        pred = Ridge(alpha=alpha).fit(inputs[fit], target).predict(inputs[assess]).astype(np.float32)
        if name != "manual":
            pred = apply_additive(base, pred, 1., task)
        elif task == "classification":
            pred = np.clip(pred, CLIP_EPS, 1 - CLIP_EPS)
        predictions[name] = pred
    predictions["base"] = base
    return predictions


def combine(parts, form, weight):
    if form.startswith("convex"):
        return (1. - weight) * parts["base"].astype(float) + weight * parts["manual"].astype(float)
    return parts[form]


def evaluate(dataset, seed, cache_root):
    split = load_split(dataset, seed)
    y = load_labels(dataset, split)
    features = load_features("all", dataset, split)[0]
    tr, va, te = (split.split.eq(part).to_numpy() for part in ("train", "valid", "test"))
    tv = tr | va
    metric, task = metric_and_task(dataset)
    cell = Path(dataset) / f"seed_{seed:03d}"
    val = make_context(load_cache(cache_path(cache_root, cell / "gnn_train.npz"), split, y, tr), features, y, tr, va, task)
    refit = make_context(load_cache(cache_path(cache_root, cell / "gnn_trainval.npz"), split, y, tv), features, y, tv, te, task)
    candidates = {form: [] for form in FORM_WEIGHTS}
    for alpha in GRID:
        parts = components(val, alpha, task)
        for form, weights in FORM_WEIGHTS.items():
            for w in weights:
                value = score_metric(y[va], combine(parts, form, w), metric)
                candidates[form].append((alpha, w, aligned(value, metric)))

    final = {}
    scores = []
    for policy in ("fixed", "tuned"):
        for form in FORM_WEIGHTS:
            valid = [item for item in candidates[form] if (policy == "tuned" or item[0] == PENALTY)
                     and np.isfinite(item[2])]
            if not valid:
                raise ValueError(f"No finite validation score for {dataset}/{seed}/{form}")
            alpha, w, _ = max(valid, key=lambda item: item[2])
            if alpha not in final:
                final[alpha] = components(refit, alpha, task)
            test_score = score_metric(y[te], combine(final[alpha], form, w), metric)
            scores.append(dict(dataset=dataset, seed=seed, task=task, metric=metric, form=form,
                               penalty_policy=policy, alpha=alpha, feature_weight=w, test_score=test_score))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True, help="matched GCN cache root")
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--seeds", default="1:6")
    parser.add_argument("--out", type=Path, default=RESULTS_ROOT / "revision_readout_controls")
    args = parser.parse_args()
    rows = []
    for dataset in parse_datasets(args.datasets):
        for seed in parse_seeds(args.seeds):
            rows.extend(evaluate(dataset, seed, args.cache_root))
    args.out.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(args.out / "seed_scores.csv", index=False)
    group = ["dataset", "task", "metric", "penalty_policy"]
    means = scores.pivot_table(index=group, columns="form", values="test_score")
    sign = np.where(means.index.get_level_values("metric") == "mae", -1., 1.)
    gaps = means.drop(columns="residual").sub(means.residual, axis=0).mul(sign, axis=0)
    gaps.to_csv(args.out / "endpoint_gaps.csv")
    gaps.gt(0).groupby(level=["task", "penalty_policy"]).sum().to_csv(args.out / "wins.csv")


if __name__ == "__main__":
    main()
