#!/usr/bin/env python
"""Train the GNN once on its fitting molecules and cache its scores and embeddings.

Use --with-oof to also prepare held-out fold predictions for the OOF controls
and the benchmark's Stacking baseline.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recap.data.datasets import parse_datasets, parse_seeds
from recap.encoders.backbones import BACKBONES
from recap.encoders.gnn import GnnConfig, prepare_gnn_cache


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", default="all")
    p.add_argument("--seeds", default="1:6", help="Comma-separated seeds or a half-open range")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cache-version", help="Override the output cache directory name")
    p.add_argument("--architecture", default="gcn")
    p.add_argument("--backbone", choices=tuple(BACKBONES), help="Use the named backbone architecture and training settings")
    p.add_argument("--fit-on", default="trainval", choices=("train", "trainval"))
    p.add_argument("--with-oof", action="store_true", help="Compute the additional GNN fold predictions")
    p.add_argument("--archived-training-order", action="store_true",
                   help="Replay the original benchmark RNG sequence: train fold GNNs before the final GNN (implies --with-oof)")
    p.add_argument("--oof-fold-mode", choices=("random", "scaffold"), help="Default: random folds with --with-oof")
    args = p.parse_args()
    with_oof = args.with_oof or args.archived_training_order
    if args.oof_fold_mode and not with_oof:
        p.error("--oof-fold-mode requires --with-oof or --archived-training-order")

    kwargs = BACKBONES[args.backbone] if args.backbone else {"architecture": args.architecture}
    cache_version = args.cache_version
    if not cache_version:
        cache_version = args.backbone or args.architecture
        if args.fit_on == "trainval":
            cache_version += "_tv"
        if args.oof_fold_mode == "scaffold":
            cache_version += "_scaffold_oof"

    for dataset in parse_datasets(args.datasets):
        for seed in parse_seeds(args.seeds):
            path = prepare_gnn_cache(GnnConfig(
                dataset=dataset, seed=seed, device=args.device, cache_version=cache_version,
                oof_fold_mode=args.oof_fold_mode or "random", fit_on=args.fit_on,
                with_oof=with_oof, archived_training_order=args.archived_training_order, **kwargs,
            ))
            print(f"Ready: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
