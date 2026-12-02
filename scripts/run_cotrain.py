#!/usr/bin/env python
"""Co-trained (end-to-end) GNN+manual fusion reconstruction baselines, one CSV per seed.

The e2e comparison: GNN co-trained with the fusion head (vs GRiC's frozen GNN + correction).
GPU-bound. Shardable + resumable; same schema as the main table.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from recap.data.datasets import ADMET_DATASETS, parse_seeds  # noqa: E402
from recap.experiments.cotrain import HEADS, run_cotrain_one  # noqa: E402
from recap.paths import RESULTS_ROOT  # noqa: E402
from recap.util.progress import ProgressReporter  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="all")
    p.add_argument("--seeds", default="1:6")
    p.add_argument("--heads", default=",".join(HEADS))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--sel-epochs", type=int, default=60)
    p.add_argument("--architecture", default="gcn", help="co-trained backbone (gcn/dmpnn/gat/gin/...)")
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--out-name", default="cotrain")
    args = p.parse_args()
    failed = False
    datasets = list(ADMET_DATASETS) if args.datasets == "all" else [d for d in args.datasets.split(",") if d]
    seeds = parse_seeds(args.seeds)
    heads = [h for h in args.heads.split(",") if h]

    out_dir = RESULTS_ROOT / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    units = [(d, s) for d in datasets for s in seeds]
    done0 = sum((out_dir / f"{d}_seed{s:03d}.csv").exists() for d, s in units)
    progress = ProgressReporter(total=len(units), label=f"{args.out_name}:{args.device}", done=done0,
                                heartbeat_path=out_dir / f".progress_{args.device.replace(':', '')}.json")
    for dataset, seed in units:
        out = out_dir / f"{dataset}_seed{seed:03d}.csv"
        if out.exists():
            continue
        try:
            rows = run_cotrain_one(dataset, seed, heads=heads, device=args.device, sel_epochs=args.sel_epochs,
                                   architecture=args.architecture, n_layers=args.n_layers)
            pd.DataFrame(rows).to_csv(out, index=False)
            progress.tick(f"{dataset}_seed{seed:03d}", ok=True)
        except Exception as exc:  # noqa: BLE001
            failed = True
            progress.tick(f"{dataset}_seed{seed:03d}: {exc}", ok=False)
    progress.finish()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
