#!/usr/bin/env python
"""Benchmark the train-only and train+validation readouts, including OOF-based Stacking.

Build both the train-only and train+validation GNN caches with --with-oof for
Stacking. GRiC uses the final GNN's fitting scores by default in both protocols.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _experiment_shards import run_shards
from recap.data.datasets import parse_datasets, parse_seeds
from recap.experiments.trainval import run_trainval_one
from recap.paths import RESULTS_ROOT


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", default="all")
    p.add_argument("--seeds", default="1:6")
    p.add_argument("--sel-cache", default="gcn")
    p.add_argument("--tv-cache", default="gcn_tv")
    p.add_argument("--block", default="all")
    p.add_argument("--residual-source", choices=("is", "oof"), default="is",
                   help="Target used for GRiC; Stacking always uses fold scores when fitting")
    p.add_argument("--out-name", help="Result directory under RECAP_RESULTS_ROOT (default: trainval_is or trainval_oof)")
    args = p.parse_args()

    directory = RESULTS_ROOT / (args.out_name or f"trainval_{args.residual_source}")
    settings = {"experiment": "trainval", "selection_cache": args.sel_cache, "refit_cache": args.tv_cache,
                "feature_block": args.block, "residual_source": args.residual_source}
    run_shards(
        directory, parse_datasets(args.datasets), parse_seeds(args.seeds), settings,
        lambda dataset, seed: run_trainval_one(dataset, seed, args.sel_cache, args.tv_cache, args.block,
                                               residual_source=args.residual_source),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
