#!/usr/bin/env python
"""Main-table fusion baselines under the train+valid protocol, one CSV per (dataset, seed).

Needs the train-only cache (--sel-cache gcn) for epoch selection and the train+valid cache
(--tv-cache gcn_tv) for the refit. Same schema as run_trainval.py so the two consolidate
into one main table. Shardable + resumable.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from recap.data.datasets import ADMET_DATASETS, parse_seeds  # noqa: E402
from recap.experiments.fusion import FUSION_TV, run_fusion_trainval_one  # noqa: E402
from recap.paths import RESULTS_ROOT  # noqa: E402
from recap.util.progress import ProgressReporter  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="all")
    p.add_argument("--seeds", default="1:6")
    p.add_argument("--sel-cache", default="gcn")
    p.add_argument("--tv-cache", default="gcn_tv")
    p.add_argument("--block", default="all")
    p.add_argument("--methods", default=",".join(FUSION_TV))
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-name", default="fusion_tv")
    args = p.parse_args()
    datasets = list(ADMET_DATASETS) if args.datasets == "all" else [d for d in args.datasets.split(",") if d]
    seeds = parse_seeds(args.seeds)
    methods = [m for m in args.methods.split(",") if m]

    out_dir = RESULTS_ROOT / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    units = [(d, s) for d in datasets for s in seeds]
    done0 = sum((out_dir / f"{d}_seed{s:03d}.csv").exists() for d, s in units)
    progress = ProgressReporter(total=len(units), label=args.out_name, done=done0,
                                heartbeat_path=out_dir / ".progress.json")
    for dataset, seed in units:
        out = out_dir / f"{dataset}_seed{seed:03d}.csv"
        if out.exists():
            continue
        try:
            rows = run_fusion_trainval_one(dataset, seed, args.sel_cache, args.tv_cache,
                                           blocks=(args.block,), methods=methods, device=args.device)
            pd.DataFrame(rows).to_csv(out, index=False)
            progress.tick(f"{dataset}_seed{seed:03d}", ok=True)
        except Exception as exc:  # noqa: BLE001
            progress.tick(f"{dataset}_seed{seed:03d}: {exc}", ok=False)
    progress.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
