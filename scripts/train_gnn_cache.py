#!/usr/bin/env python3
"""Train Stage-1 GNN backbones once per split and cache frozen scores and embeddings.

Manuscript coverage:
    - Primary 20-epoch train+validation GCN cache (``--fit-on trainval``; Tables 2-4).
    - Nine train-only GNN architectures (``--fit-on train --backbone <name>``; Table 6).
    - Optional three-fold out-of-fold predictions (``--with-oof``; Section 3.5, Tables S19-S24).

Example:
    python scripts/train_gnn_cache.py --datasets all --seeds 1:6 --device cuda:0
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recap.data.datasets import parse_datasets, parse_seeds
from recap.encoders.backbones import BACKBONES
from recap.encoders.gnn import GnnConfig, prepare_gnn_cache


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--datasets", default="all", help="'all' or comma-separated endpoints.")
    parser.add_argument(
        "--seeds",
        default="1:6",
        help="Comma-separated seeds or half-open interval START:STOP.",
    )
    parser.add_argument("--device", default="cuda:0", help="PyTorch device (e.g. 'cpu', 'cuda:0').")
    parser.add_argument("--cache-version", default=None, help="Explicit output cache directory name.")
    parser.add_argument("--architecture", default="gcn", help="Base GNN architecture when --backbone is unset.")
    parser.add_argument(
        "--backbone",
        choices=tuple(BACKBONES),
        default=None,
        help="Named 9-backbone preset from Table 6.",
    )
    parser.add_argument(
        "--fit-on",
        default="trainval",
        choices=("train", "trainval"),
        help="Fitting partition for Stage-1 training.",
    )
    parser.add_argument(
        "--with-oof",
        action="store_true",
        help="Also train 3 auxiliary fold encoders for OOF ablation / stacking.",
    )
    parser.add_argument(
        "--archived-training-order",
        action="store_true",
        help="Replay historical fold-first RNG sequence before training the full-pool GNN.",
    )
    parser.add_argument(
        "--oof-fold-mode",
        choices=("random", "scaffold"),
        default=None,
        help="Fold partitioning mode when --with-oof is enabled.",
    )
    args = parser.parse_args()
    with_oof = args.with_oof or args.archived_training_order
    if args.oof_fold_mode and not with_oof:
        parser.error("--oof-fold-mode requires --with-oof or --archived-training-order.")
    return args


def main() -> int:
    """Build all requested GNN caches."""
    args = parse_args()
    with_oof = args.with_oof or args.archived_training_order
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
            cache_path = prepare_gnn_cache(
                GnnConfig(
                    dataset=dataset,
                    seed=seed,
                    device=args.device,
                    cache_version=cache_version,
                    oof_fold_mode=args.oof_fold_mode or "random",
                    fit_on=args.fit_on,
                    with_oof=with_oof,
                    archived_training_order=args.archived_training_order,
                    **kwargs,
                )
            )
            print(f"Ready: {cache_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
