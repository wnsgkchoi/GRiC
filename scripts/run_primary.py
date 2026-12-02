#!/usr/bin/env python
"""Evaluate fixed-penalty GRiC on the official test set, one CSV per endpoint and seed."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _experiment_shards import run_shards
from recap.data.datasets import parse_datasets, parse_seeds
from recap.experiments.primary import score_gric
from recap.paths import RESULTS_ROOT


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", default="all")
    p.add_argument("--seeds", default="1:6", help="Comma-separated seeds or a half-open range")
    p.add_argument("--residual-source", choices=("is", "oof"), default="is",
                   help="Use the frozen GNN's fitting scores (default) or cached held-out fold scores")
    p.add_argument("--fit-on", choices=("train", "trainval"), default="trainval")
    p.add_argument("--cache-version", help="Defaults to gcn_tv for trainval and gcn for train")
    p.add_argument("--out-name", help="Result directory under RECAP_RESULTS_ROOT (default: primary_is or primary_oof)")
    args = p.parse_args()

    version = args.cache_version or ("gcn_tv" if args.fit_on == "trainval" else "gcn")
    directory = RESULTS_ROOT / (args.out_name or f"primary_{args.residual_source}")
    settings = {"experiment": "gric", "cache_version": version, "fit_on": args.fit_on,
                "residual_source": args.residual_source, "feature_block": "all"}
    run_shards(
        directory, parse_datasets(args.datasets), parse_seeds(args.seeds), settings,
        lambda dataset, seed: [score_gric(dataset, seed, version, residual_source=args.residual_source,
                                          fit_on=args.fit_on)],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
