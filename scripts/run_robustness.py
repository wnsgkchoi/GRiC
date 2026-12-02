#!/usr/bin/env python
"""Historical OOF backbone comparison, using train-only caches built with --with-oof (seeds 0–4)."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from filelock import FileLock

from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import metric_and_task
from recap.experiments.robustness import BACKBONES, run_robustness_one
from recap.paths import RESULTS_ROOT  # noqa: E402
from recap.util.progress import ProgressReporter  # noqa: E402


def _complete(frame, dataset, seed):
    if frame.empty:
        return False
    metric, task = metric_and_task(dataset)
    expected = {"dataset": dataset, "seed": seed, "split": "test", "metric": metric, "task": task}
    if "residual_source" in frame:
        expected["residual_source"] = "oof"
    if any(key not in frame or not frame[key].eq(value).all() for key, value in expected.items()):
        raise ValueError("Shard belongs to another dataset, seed or protocol; choose another --out-name")
    expected_pairs = {(bb, variant) for bb in BACKBONES for variant in ("gnn_only", "recap", "recap_valtuned")}
    pairs = frame[["backbone", "variant"]]
    observed = set(pairs.itertuples(index=False, name=None))
    if observed - expected_pairs:
        raise ValueError("Unexpected backbone or variant in robustness shard; choose another --out-name")
    return observed == expected_pairs and not pairs.duplicated().any() and np.isfinite(frame.value).all()


def score_shard(out, dataset, seed):
    with FileLock(str(out) + ".lock"):
        if out.exists():
            try:
                stored = pd.read_csv(out, float_precision="round_trip")
            except pd.errors.EmptyDataError:
                stored = pd.DataFrame()
            if _complete(stored, dataset, seed):
                if "residual_source" in stored:
                    return
                # Prior releases produced OOF-only rows without a source column.
                frame = stored.assign(residual_source="oof")
            else:
                # Keep an interrupted/partial run out of CSV consolidation while retrying.
                out.replace(out.with_suffix(".csv.incomplete"))
                frame = None
        else:
            frame = None
        if frame is None:
            frame = pd.DataFrame(run_robustness_one(dataset, seed, residual_source="oof"))
            if not _complete(frame, dataset, seed):
                raise ValueError("Incomplete backbone comparison")
        temp = out.with_suffix(".csv.tmp")
        frame.to_csv(temp, index=False)
        temp.replace(out)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="all")
    p.add_argument("--seeds", default="0:5")
    p.add_argument("--out-name", default="robustness")
    args = p.parse_args()
    failed = False
    datasets = parse_datasets(args.datasets)
    seeds = parse_seeds(args.seeds)

    out_dir = RESULTS_ROOT / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    units = [(d, s) for d in datasets for s in seeds]
    heartbeat_lock = FileLock(out_dir / ".progress.lock")
    with heartbeat_lock:
        progress = ProgressReporter(total=len(units), label=args.out_name, heartbeat_path=out_dir / ".progress.json")
    for dataset, seed in units:
        out = out_dir / f"{dataset}_seed{seed:03d}.csv"
        try:
            score_shard(out, dataset, seed)
        except Exception as exc:  # noqa: BLE001
            failed = True
            with heartbeat_lock:
                progress.tick(f"{out.stem}: {exc}", ok=False)
        else:
            with heartbeat_lock:
                progress.tick(out.stem)
    progress.finish()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
