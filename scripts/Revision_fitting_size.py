#!/usr/bin/env python
"""Refit a frozen GCN and three fixed-penalty readouts at each nested fitting size.

Uses the six diagnostic endpoints and their original validation and test partitions.
The optional --cache-root has DATASET/seed_NNN/n_N/gnn_trainval.npz cells in
the same order as the nested schedule. The default regenerates each GCN on CPU.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from Revision_matched import PENALTY, cache_path, fresh_gcn, load_cache, readout_predictions
from recap.correction.residual import CLIP_EPS
from recap.data.datasets import parse_seeds
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.eval.metrics import aligned, score_metric
from recap.preprocess.manual import preprocess_encoder, preprocess_manual
from recap.paths import RESULTS_ROOT

DATASETS = ("dili", "cyp2c9_substrate_carbonmangels", "ames", "half_life_obach", "vdss_lombardo", "solubility_aqsoldb")
SIZES = (100, 200, 400, 800, 1600, "full")


def nested_order(indices, labels, task, seed):
    """Class-proportional deterministic prefix order, within an original split."""
    rng = np.random.default_rng(seed)
    indices = np.asarray(indices, dtype=int)
    if task != "classification":
        return rng.permutation(indices)
    classes, counts = np.unique(labels[indices], return_counts=True)
    queues = [rng.permutation(indices[labels[indices] == c]) for c in classes]
    used = np.zeros(len(classes), dtype=int)
    order = []
    for k in range(len(indices)):
        deficit = (k + 1) * counts / len(indices) - used
        deficit[used == counts] = -np.inf
        c = int(np.argmax(deficit))
        order.append(int(queues[c][used[c]]))
        used[c] += 1
    return np.asarray(order, dtype=int)


def make_schedule(split, labels, task, seed, sizes=SIZES):
    membership = split["split"].to_numpy()
    tr = nested_order(np.flatnonzero(membership == "train"), labels, task, seed)
    va = nested_order(np.flatnonzero(membership == "valid"), labels, task, seed + 100000)
    te = np.flatnonzero(membership == "test")
    total = len(tr) + len(va)
    budgets = sorted({total if str(n) == "full" else int(n) for n in sizes if str(n) == "full" or 0 < int(n) <= total})
    entries = []
    for n in budgets:
        nt = int(np.floor(n * len(tr) / total + 0.5))
        selected_tr, selected_va = tr[:nt], va[:n - nt]
        reason = None
        if len(selected_tr) < 3 or not len(selected_va) or not len(te):
            reason = "requires >=3 train rows and nonempty validation/test"
        if task == "classification":
            for name, idx, minimum in (("train", selected_tr, 3), ("trainval", np.r_[selected_tr, selected_va], 3), ("valid", selected_va, 1), ("test", te, 1)):
                counts = np.bincount(labels[idx].astype(int), minlength=2)
                if len(counts) != 2 or np.min(counts) < minimum:
                    reason = f"{name} requires both binary classes with >= {minimum} each; counts={counts.tolist()}"
                    break
        chosen = np.r_[selected_tr, selected_va, te]
        rows = split.iloc[chosen][["split", "source", "source_row_id"]].copy()
        entries.append({"n": n, "full": n == total, "n_train": len(selected_tr), "n_valid": len(selected_va), "n_test": len(te), "indices": chosen.tolist(), "rows": rows.to_dict("records"), "status": "invalid" if reason else "pending", "reason": reason})
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    p.add_argument("--seeds", default="1:6")
    p.add_argument("--sizes", nargs="+", default=SIZES)
    p.add_argument("--out", type=Path, default=RESULTS_ROOT / "revision_fitting_size")
    p.add_argument("--cache-root", type=Path)
    args = p.parse_args()
    if any(str(n) != "full" and (not str(n).isdigit() or int(n) < 1) for n in args.sizes):
        p.error("sizes must be positive integers or full")
    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        metric, task = metric_and_task(ds)
        for seed in parse_seeds(args.seeds):
            split = load_split(ds, seed)
            labels = load_labels(ds, split)
            for entry in make_schedule(split, labels, task, seed, args.sizes):
                n = entry["n"]
                if entry["status"] == "invalid":
                    print(f"Skipping {ds} seed {seed} n={n}: {entry['reason']}")
                    continue
                idx = entry["indices"]
                subset = split.iloc[idx].reset_index(drop=True)
                y = labels[idx]
                fit = subset.split.to_numpy() != "test"
                path = Path(ds) / f"seed_{seed:03d}" / f"n_{n}" / "gnn_trainval.npz"
                if args.cache_root:
                    gnn = load_cache(cache_path(args.cache_root, path), subset, y, fit)
                else:
                    (args.out / path).parent.mkdir(parents=True, exist_ok=True)
                    gnn = fresh_gcn(subset, y, ds, seed, task, "trainval", args.out / path)
                raw = load_features("all", ds, subset)[0]
                preds, _, _ = readout_predictions(gnn, raw, y, fit, ~fit, task, (PENALTY,),
                                                  ("residual", "residual_is"))
                # The diagnostic comparator used sklearn ridge on float32 features.
                x = np.column_stack((preprocess_encoder(gnn[0], fit), preprocess_manual(raw, fit)))
                pred = Ridge(alpha=PENALTY).fit(x[fit], y[fit]).predict(x[~fit]).astype(np.float32)
                if task == "classification":
                    pred = np.clip(pred, CLIP_EPS, 1 - CLIP_EPS)
                concat = score_metric(y[~fit].astype(float), pred, metric)
                row = dict(dataset=ds, seed=seed, n=n, task=task, metric=metric, concat_fixed=concat)
                for op, name in (("residual", "oof"), ("residual_is", "is")):
                    score = score_metric(y[~fit].astype(float), preds[op][:, 0], metric)
                    row[name] = score
                    row[name + "_gain"] = aligned(score - concat, metric)
                rows.append(row)
                print(f"Scored {ds} seed {seed} n={n}", flush=True)
    if not rows:
        raise ValueError("No valid fitting-size cells for the requested schedule")
    all_cells = pd.DataFrame(rows)
    all_cells.to_csv(args.out / "learning_curve.csv", index=False)
    all_cells.groupby(["dataset", "n", "metric"])[["is_gain", "oof_gain"]].agg(
        ["mean", "std", "count"]).to_csv(args.out / "paired_size_summary.csv")


if __name__ == "__main__":
    main()
