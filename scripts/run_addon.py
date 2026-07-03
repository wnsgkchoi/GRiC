#!/usr/bin/env python
"""Add-on experiment: does the GRiC corrector raise a *given* GNN's accuracy WITHOUT
out-of-fold cross-fitting, i.e. used as a pure post-hoc add-on on a frozen backbone?

Per (dataset, seed, backbone) we reuse the committed per-backbone caches (which store both
the out-of-fold prediction `oof` and the all-data final prediction `fin`) and score three
variants on the fixed test split, fixed lambda=3000:
  gnn_only        : the backbone alone (fin)
  recap_oof       : GRiC with the out-of-fold residual target  y - oof   (the convention)
  recap_insample  : GRiC with the in-sample residual target    y - fin   (NO cross-fitting)

If recap_insample also beats gnn_only across backbones, the corrector works as a drop-in
add-on with no OOF machinery -- the claim for the add-on subsection. CPU only, resumable
(one CSV per dataset,seed). No GNN is retrained.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from recap.correction.residual import apply_additive, residual_target, ridge_corrector  # noqa: E402
from recap.data.datasets import ADMET_DATASETS, parse_seeds  # noqa: E402
from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task  # noqa: E402
from recap.eval.metrics import score_all, score_metric  # noqa: E402
from recap.paths import RESULTS_ROOT  # noqa: E402
from recap.preprocess.manual import preprocess_manual  # noqa: E402
from recap.util.progress import ProgressReporter  # noqa: E402

LAM, BETA, CLIP = 3000.0, 1.0, 1e-6
BACKBONES = ("gcn", "gin", "gat", "sage", "gcn_wide", "attentivefp", "dmpnn", "gine_deep", "attentivefp_deep")


def run_one(dataset: str, seed: int, block: str = "all") -> list[dict]:
    split = load_split(dataset, seed)
    labels = load_labels(dataset, split)
    metric, task = metric_and_task(dataset)
    tr = split["split"].to_numpy() == "train"
    te = split["split"].to_numpy() == "test"
    manual = preprocess_manual(load_features(block, dataset, split)[0], tr)
    y = labels.astype(np.float64)

    rows: list[dict] = []
    for bb in BACKBONES:
        try:
            _h, oof, fin = load_gnn_cache(bb, dataset, seed, split)
        except FileNotFoundError:
            continue
        if task == "classification":
            oof, fin = np.clip(oof, CLIP, 1 - CLIP), np.clip(fin, CLIP, 1 - CLIP)
        resid_oof = residual_target(y[tr], oof[tr])   # convention: out-of-fold residual
        resid_ins = residual_target(y[tr], fin[tr])   # no cross-fitting: in-sample residual
        recap_oof = apply_additive(fin, ridge_corrector(manual, tr, resid_oof, LAM, seed + 101)[1], BETA, task)
        recap_ins = apply_additive(fin, ridge_corrector(manual, tr, resid_ins, LAM, seed + 101)[1], BETA, task)
        for name, pred in (("gnn_only", fin), ("recap_oof", recap_oof), ("recap_insample", recap_ins)):
            rows.append({
                "dataset": dataset, "seed": seed, "backbone": bb, "variant": name,
                "split": "test", "metric": metric, "task": task,
                "value": float(score_metric(labels[te], pred[te], metric)),
                **score_all(labels[te], pred[te], task),
            })
    return rows


def main() -> int:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="all")
    p.add_argument("--seeds", default="0:5")
    p.add_argument("--out-name", default="addon")
    args = p.parse_args()
    datasets = list(ADMET_DATASETS) if args.datasets == "all" else [d for d in args.datasets.split(",") if d]
    seeds = parse_seeds(args.seeds)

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
            pd.DataFrame(run_one(dataset, seed)).to_csv(out, index=False)
            progress.tick(f"{dataset}_seed{seed:03d}", ok=True)
        except Exception as exc:  # noqa: BLE001
            progress.tick(f"{dataset}_seed{seed:03d}: {exc}", ok=False)
    progress.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
