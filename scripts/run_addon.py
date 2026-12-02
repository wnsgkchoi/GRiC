#!/usr/bin/env python
"""Score in-sample GRiC on cached, train-only backbones (Supplementary Table S4).

Build the chosen backbones with --fit-on train. Use --with-oof when building
and scoring the caches to also evaluate the cross-fitting control.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from _experiment_shards import run_shards
from recap.correction import GRiC
from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task
from recap.eval.metrics import score_all, score_metric
from recap.paths import RESULTS_ROOT

BACKBONES = ("gcn", "gin", "gat", "sage", "gcn_wide", "attentivefp", "dmpnn", "gine_deep", "attentivefp_deep")


def run_one(dataset: str, seed: int, block: str = "all", *, backbones=BACKBONES, with_oof=False) -> list[dict]:
    split = load_split(dataset, seed)
    labels = load_labels(dataset, split)
    metric, task = metric_and_task(dataset)
    fit = split["split"].eq("train").to_numpy()
    test = split["split"].eq("test").to_numpy()
    features = load_features(block, dataset, split)[0]
    rows: list[dict] = []
    for backbone in backbones:
        _, oof, frozen = load_gnn_cache(backbone, dataset, seed, split, require_oof=with_oof, fit_on="train")
        base = frozen[test]
        if task == "classification":
            base = np.clip(base, 1e-6, 1 - 1e-6)
        predictions = {"gnn_only": base}
        targets = {"recap_insample": frozen}
        if with_oof:
            targets["recap_oof"] = oof
        for name, scores in targets.items():
            model = GRiC(task).fit(features[fit], labels[fit], scores[fit])
            predictions[name] = model.predict(features[test], base)
        for name, prediction in predictions.items():
            rows.append({
                "dataset": dataset, "seed": seed, "backbone": backbone, "variant": name,
                "split": "test", "metric": metric, "task": task,
                "value": float(score_metric(labels[test], prediction, metric)),
                **score_all(labels[test], prediction, task),
            })
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", default="all")
    p.add_argument("--seeds", default="0:5")
    p.add_argument("--backbones", nargs="+", choices=BACKBONES, default=BACKBONES)
    p.add_argument("--with-oof", action="store_true")
    p.add_argument("--out-name", help="Defaults to addon_is or addon_is_oof under RECAP_RESULTS_ROOT")
    args = p.parse_args()

    directory = RESULTS_ROOT / (args.out_name or ("addon_is_oof" if args.with_oof else "addon_is"))
    settings = {"experiment": "train_only_addon", "with_oof": args.with_oof, "backbones": sorted(set(args.backbones))}
    run_shards(
        directory, parse_datasets(args.datasets), parse_seeds(args.seeds), settings,
        lambda dataset, seed: run_one(dataset, seed, backbones=settings["backbones"], with_oof=args.with_oof),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
