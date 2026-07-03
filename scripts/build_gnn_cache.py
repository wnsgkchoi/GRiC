#!/usr/bin/env python
"""Deterministic GNN cache generation (sharded by dataset/seed/device).

Run with CUBLAS_WORKSPACE_CONFIG=:4096:8 for bit-reproducible caches.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recap.data.datasets import ADMET_DATASETS, parse_seeds  # noqa: E402
from recap.encoders.gnn import GnnConfig, prepare_gnn_cache  # noqa: E402
from recap.paths import GNN_CACHE_ROOT  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="all")
    p.add_argument("--seeds", default="0:30")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cache-version", default="gcn")
    p.add_argument("--architecture", default="gcn")
    p.add_argument("--backbone", default=None, help="BACKBONES key; overrides arch/version/hparams")
    p.add_argument("--oof-fold-mode", default="random", choices=("random", "scaffold"))
    p.add_argument("--fit-on", default="train", choices=("train", "trainval"),
                   help="trainval = TDC-style refit on train+valid (use a distinct --cache-version, e.g. gcn_tv)")
    args = p.parse_args()

    if args.backbone:
        from recap.encoders.backbones import BACKBONES

        kwargs = dict(BACKBONES[args.backbone])
        cache_version = args.backbone
    else:
        kwargs = {"architecture": args.architecture}
        cache_version = args.cache_version

    datasets = list(ADMET_DATASETS) if args.datasets == "all" else [d for d in args.datasets.split(",") if d]
    seeds = parse_seeds(args.seeds)
    for dataset in datasets:
        for seed in seeds:
            out = GNN_CACHE_ROOT / cache_version / f"{dataset}_seed{seed:03d}.npz"
            if out.exists():
                continue
            prepare_gnn_cache(
                GnnConfig(dataset=dataset, seed=seed, device=args.device, cache_version=cache_version,
                          oof_fold_mode=args.oof_fold_mode, fit_on=args.fit_on, **kwargs)
            )
            print(f"{dataset} seed{seed:03d} done", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
