#!/usr/bin/env python
"""Test alignment, correction-label budgets and the MolLogP refits of the in-sample corrector.

Run Revision_matched.py first. --matched-dir contains DATASET/seed_NNN/gnn_trainval.npz
with source, source_row_id, split, y and the full-pool GCN score pred. Split manifests
and molecular feature blocks come from RECAP_DATA_ROOT. Fitting rows are sorted by
source and source_row_id before the shared, nested draws. No GNN is retrained.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recap.correction.residual import CLIP_EPS
from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.paths import RESULTS_ROOT
from recap.preprocess.manual import preprocess_manual

PENALTY = 3000.0
CHEM_ENDPOINTS = {"lipophilicity_astrazeneca", "solubility_aqsoldb"}


def ridge_weights(x, targets):
    """Sum-loss ridge with an unpenalized intercept; each target is one column."""
    mean_x, mean_y = x.mean(axis=0), targets.mean(axis=0)
    centered, responses = x - mean_x, targets - mean_y
    if len(x) < x.shape[1]:
        gram = centered @ centered.T
        gram.flat[:: len(gram) + 1] += PENALTY
        weights = centered.T @ solve(gram, responses, assume_a="pos")
    else:
        gram = centered.T @ centered
        gram.flat[:: len(gram) + 1] += PENALTY
        weights = solve(gram, centered.T @ responses, assume_a="pos")
    return weights, mean_y - mean_x @ weights


def load_scores(file, split, y, fit_on, *, seed, dataset, architecture, need_oof=False):
    """Align cached predictions to molecule IDs and check the originating fit."""
    keys = ["source", "source_row_id"]
    expected = pd.MultiIndex.from_frame(split[keys])
    with np.load(file, allow_pickle=False) as z:
        for key, expected_value in (("dataset", dataset), ("seed", seed), ("architecture", architecture)):
            if key in z and z[key].item() != expected_value:
                raise ValueError(f"{file}: {key} metadata disagrees with {expected_value}")
        saved = pd.MultiIndex.from_arrays([z[k] for k in keys])
        if not saved.is_unique or not expected.is_unique or len(saved) != len(expected):
            raise ValueError(f"Row identities are not one-to-one in {file}")
        order = saved.get_indexer(expected)
        if (order < 0).any():
            raise ValueError(f"Missing source rows in {file}")
        np.testing.assert_array_equal(z["y"][order], y)
        if "drug" in z:
            np.testing.assert_array_equal(z["drug"][order], split["drug"].to_numpy())
        roles = split["split"].to_numpy()
        if fit_on == "trainval":
            np.testing.assert_array_equal(z["split"][order] == "test", roles == "test")
        else:
            np.testing.assert_array_equal(z["split"][order], roles)
        if "fit_on" in z and z["fit_on"].item() != fit_on:
            raise ValueError(f"{file} was not fitted on {fit_on}")
        pred = z["pred"][order].astype(float)
        if not np.isfinite(pred).all():
            raise ValueError(f"Nonfinite final predictions in {file}")
        oof = z["oof_pred"][order].astype(float) if need_oof else None
        if need_oof:
            np.testing.assert_array_equal(np.isfinite(oof), roles == "train")
    return pred, oof


def budget_fit(xf, xt, yf, pf, pt):
    """Residualized ridge predictions at fixed and freely estimated GNN coefficients."""
    values = np.column_stack((yf, pf))
    centered = values - values.mean(axis=0)
    q = xf - xf.mean(axis=0)
    gram = q @ q.T
    gram.flat[:: len(q) + 1] += PENALTY
    dual = solve(gram, centered, assume_a="pos")
    denom = np.sum(dual[:, 1:] * centered[:, 1:], axis=0)
    # A constant frozen predictor makes the free slope unidentifiable.
    gamma = np.divide(dual[:, 0] @ centered[:, 1:], denom, out=np.full_like(denom, np.nan), where=denom > 0)
    fits = (xt - xf.mean(axis=0)) @ (q.T @ dual) + values.mean(axis=0)
    remainder = pt - fits[:, 1:]
    return fits[:, :1], remainder, gamma


def label_budgets(xf, xt, yf, yt, pf, pt, binary, seeds):
    for draw in range(8):
        order = np.random.default_rng(1729 + draw).permutation(len(yf))
        for n in (32, 64, 128, 256):
            if n > len(order):
                continue
            rows = order[:n]
            base, remainder, gamma = budget_fit(xf[rows], xt, yf[rows], pf[rows], pt)
            for j, seed in enumerate(seeds):
                preds = base + remainder[:, [j]] * np.array([1.0, gamma[j]])
                if binary:
                    loss = ((yt[:, None] - np.clip(preds, CLIP_EPS, 1 - CLIP_EPS)) ** 2).mean(axis=0)
                else:
                    loss = np.abs(yt[:, None] - preds).mean(axis=0)
                yield dict(
                    seed=seed, draw=draw, budget=n, gamma=gamma[j], fixed_loss=loss[0], free_loss=loss[1]
                )


def analyze(dataset, seeds, matched_dir):
    split = load_split(dataset, seeds[0]).sort_values(["source", "source_row_id"])
    fit = split.source.to_numpy() == "train_val"
    y = load_labels(dataset, split).astype(float)
    yf, yt = y[fit], y[~fit]
    raw, _, names = load_features("all", dataset, split)
    x = preprocess_manual(raw, fit).astype(float)
    xf, xt = x[fit], x[~fit]
    binary = metric_and_task(dataset)[1] == "classification"
    predictions = []
    for seed in seeds:
        path = matched_dir / dataset / f"seed_{seed:03d}" / "gnn_trainval.npz"
        p, _ = load_scores(path, split, y, "trainval", seed=seed, dataset=dataset, architecture="gcn")
        predictions.append(np.clip(p, CLIP_EPS, 1 - CLIP_EPS) if binary else p)
    targets = yf[:, None] - np.column_stack(predictions)[fit]
    pf, pt = np.column_stack(predictions)[fit], np.column_stack(predictions)[~fit]
    w, intercept = ridge_weights(xf, targets)
    corr = xt @ w + intercept
    alignment = []
    for j, seed in enumerate(seeds):
        p, c = pt[:, j], corr[:, j]
        benefit, cost = 2 * np.mean((yt - p) * c), np.mean(c * c)
        denominator = np.var(p)
        slope = np.mean((p - p.mean()) * (p + c)) / denominator if denominator else np.nan
        alignment.append(
            dict(
                seed=seed,
                alignment=benefit,
                correction_square=cost,
                raw_gain=benefit - cost,
                effective_slope=slope,
                clip_fraction=np.mean((p + c < CLIP_EPS) | (p + c > 1 - CLIP_EPS)) if binary else np.nan,
            )
        )
    chemistry = []
    if dataset in CHEM_ENDPOINTS:
        (idx,) = np.flatnonzero([s.split(":")[-1].lower() == "mollogp" for s in names])
        only = np.arange(len(names)) == idx
        for method, cols in [("all", np.ones_like(only)), ("omit_logP", ~only), ("logP_only", only)]:
            beta, b = (w, intercept) if method == "all" else ridge_weights(xf[:, cols], targets)
            pred = pt + xt[:, cols] @ beta + b
            for j, seed in enumerate(seeds):
                logp = beta[idx if method == "all" else 0, j] if method != "omit_logP" else np.nan
                chemistry.append(
                    dict(
                        seed=seed,
                        method=method,
                        logp_weight=logp,
                        abs_weight_rank=1 + np.sum(abs(w[:, j]) > abs(w[idx, j]))
                        if method == "all"
                        else np.nan,
                        base_mae=np.abs(yt - pt[:, j]).mean(),
                        mae=np.abs(yt - pred[:, j]).mean(),
                    )
                )
    return {
        "alignment": alignment,
        "label_budget": list(label_budgets(xf, xt, yf, yt, pf, pt, binary, seeds)),
        "logp_refits": chemistry,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-dir", required=True, type=Path)
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--seeds", default="1:6", help="Comma-separated or half-open START:STOP")
    parser.add_argument("--out", type=Path, default=RESULTS_ROOT / "revision_correction")
    args = parser.parse_args()
    seeds, datasets = parse_seeds(args.seeds), parse_datasets(args.datasets)
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        parser.error("Specify distinct, non-negative seed IDs")
    if not datasets or len(set(datasets)) != len(datasets):
        parser.error("Specify at least one endpoint, with distinct names")
    collected = {}
    for dataset in datasets:
        for name, rows in analyze(dataset, seeds, args.matched_dir).items():
            collected.setdefault(name, []).extend(dict(dataset=dataset, **row) for row in rows)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in collected.items():
        if rows:
            pd.DataFrame(rows).to_csv(args.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
