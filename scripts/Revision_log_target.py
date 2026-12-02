#!/usr/bin/env python
"""Compare supplied and natural-log targets on the four positive Spearman endpoints.

Recreate the fixed-penalty experiment (Table S24). Each target scale has its
own CPU GCN, three cross-fitting folds, and final train-plus-validation fit.
The test labels always remain on the supplied scale. The output contains one
official test score per dataset, seed, target scale and readout.
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from Revision_matched import PENALTY, fit_on_grid, fresh_gcn
from recap.baselines.readouts import stacking_input
from recap.data.datasets import parse_seeds
from recap.data.loaders import load_features, load_labels, load_split
from recap.eval.metrics import score_metric
from recap.paths import RESULTS_ROOT
from recap.preprocess.manual import preprocess_encoder, preprocess_manual

ENDPOINTS = ("vdss_lombardo", "half_life_obach", "clearance_microsome_az", "clearance_hepatocyte_az")


def score_scale(gnn, features, labels, raw_labels, fit, test):
    embedding, oof, base = gnn
    target = np.asarray(labels[fit], dtype=np.float64)
    inputs = {
        "manual": features,
        "concat": np.column_stack((preprocess_encoder(embedding, fit), features)),
        "stacking": stacking_input(features, oof, base, fit),
        "residual_oof": features,
    }
    predictions = {"gnn_only": base[test]}
    for name, x in inputs.items():
        y = target - oof[fit] if name == "residual_oof" else target
        pred = fit_on_grid(x, y, fit, test, np.array([PENALTY]))[:, 0]
        predictions[name] = base[test] + pred if name == "residual_oof" else pred
    return {name: score_metric(raw_labels[test], p, "spearman") for name, p in predictions.items()}


def run(dataset, seed):
    split = load_split(dataset, seed)
    raw_labels = load_labels(dataset, split).astype(np.float64)
    if not np.all(np.isfinite(raw_labels) & (raw_labels > 0)):
        raise ValueError(f"{dataset} contains a nonfinite or nonpositive target")
    fit = split.split.isin(("train", "valid")).to_numpy()
    test = split.split.eq("test").to_numpy()
    features = preprocess_manual(load_features("all", dataset, split)[0], fit)
    rows = []
    with tempfile.TemporaryDirectory() as scratch:
        for scale, labels in (("supplied", raw_labels), ("logarithm", np.log(raw_labels))):
            gnn = fresh_gcn(split, labels.astype(np.float32), dataset, seed, "regression",
                            "trainval", Path(scratch) / "gnn.npz")
            for name, value in score_scale(gnn, features, labels, raw_labels, fit, test).items():
                rows.append(dict(dataset=dataset, seed=seed, target_scale=scale,
                                 method=name, spearman=value))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(ENDPOINTS), help="comma-separated Spearman endpoints")
    parser.add_argument("--seeds", default="1:6", help="comma-separated IDs or start:stop (exclusive)")
    parser.add_argument("--out", type=Path, default=RESULTS_ROOT / "revision_log_target.csv")
    args = parser.parse_args()
    datasets = args.datasets.split(",")
    if set(datasets) - set(ENDPOINTS):
        parser.error(f"supported endpoints: {', '.join(ENDPOINTS)}")
    rows = []
    for dataset in datasets:
        for seed in parse_seeds(args.seeds):
            rows.extend(run(dataset, seed))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
