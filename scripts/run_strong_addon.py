#!/usr/bin/env python
"""Strong-backbone add-on experiment: train a strong GNN *tuned per dataset* to its best (no
overfitting), then bolt the GRiC corrector on top WITHOUT out-of-fold cross-fitting and ask whether
it still raises accuracy. This is the "given a well-trained GNN, GRiC works as a drop-in add-on"
demonstration (paper subsection on add-on use).

The backbone is a strong D-MPNN. For each (dataset, seed) we run a small, naive per-dataset
hyperparameter search -- hidden_dim in {128,256} x depth in {3,5} -- training each on the train
split with early stopping on validation (best weights restored), and select the configuration with
the best validation primary metric. This is the "well-trained GNN" a practitioner would obtain, not
a single fixed config. We then score, on the fixed test split:
  gnn_only        : the selected, early-stopped strong D-MPNN alone
  recap_insample  : that D-MPNN + GRiC, in-sample residual target  y - fin  (NO OOF)

GPU. Resumable: one CSV per (dataset, seed). Shard datasets across GPUs with --device/--datasets.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from recap.correction.residual import apply_additive, residual_target, ridge_corrector  # noqa: E402
from recap.data.datasets import ADMET_DATASETS, parse_seeds  # noqa: E402
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task  # noqa: E402
from recap.encoders.gnn import GnnConfig, _fit_model, _mol_to_graph, _predict  # noqa: E402
from recap.eval.metrics import aligned, score_all, score_metric  # noqa: E402
from recap.paths import RESULTS_ROOT  # noqa: E402
from recap.preprocess.manual import preprocess_manual  # noqa: E402

LAM, BETA, CLIP = 3000.0, 1.0, 1e-6
# naive per-dataset grid over the strong D-MPNN's capacity; epochs handled by early stopping
GRID = [dict(hidden_dim=h, n_layers=d) for h in (128, 256) for d in (3, 5)]


def _cfg(dataset, seed, device, hidden_dim, n_layers) -> GnnConfig:
    return GnnConfig(dataset=dataset, seed=seed, architecture="dmpnn", hidden_dim=hidden_dim,
                     n_layers=n_layers, epochs=200, lr=1e-3, batch_size=128, device=device,
                     early_stop=True, patience=25)


def run_one(dataset: str, seed: int, device: str, block: str = "all") -> list[dict]:
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    split = load_split(dataset, seed)
    labels = load_labels(dataset, split)
    metric, task = metric_and_task(dataset)
    sp = split["split"].to_numpy()
    tr = sp == "train"
    te = sp == "test"
    tr_idx = np.flatnonzero(tr)
    va_idx = np.flatnonzero(sp == "valid")
    graphs = [_mol_to_graph(s, y) for s, y in zip(split["drug"], labels)]

    # naive per-dataset search: train each config (early-stopped on valid), pick best on valid
    best = None
    for g in GRID:
        cfg = _cfg(dataset, seed, device, **g)
        model = _fit_model(graphs, tr_idx, cfg, task, val_indices=va_idx)
        vp = _predict(model, graphs, va_idx, cfg, task)
        if task == "classification":
            vp = np.clip(vp, CLIP, 1 - CLIP)
        vscore = aligned(score_metric(labels[va_idx], vp, metric), metric)
        if best is None or vscore > best[0]:
            best = (vscore, model, cfg, g)
    _vscore, model, cfg, gsel = best

    fin = _predict(model, graphs, np.arange(len(graphs)), cfg, task)
    if task == "classification":
        fin = np.clip(fin, CLIP, 1 - CLIP)
    manual = preprocess_manual(load_features(block, dataset, split)[0], tr)
    y = labels.astype(np.float64)
    resid_ins = residual_target(y[tr], fin[tr])                # NO cross-fitting
    recap_ins = apply_additive(fin, ridge_corrector(manual, tr, resid_ins, LAM, seed + 101)[1], BETA, task)

    rows = []
    for name, pred in (("gnn_only", fin), ("recap_insample", recap_ins)):
        rows.append({
            "dataset": dataset, "seed": seed, "backbone": "dmpnn_strong", "variant": name,
            "sel_hidden": gsel["hidden_dim"], "sel_depth": gsel["n_layers"],
            "split": "test", "metric": metric, "task": task,
            "value": float(score_metric(labels[te], pred[te], metric)),
            **score_all(labels[te], pred[te], task),
        })
    return rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="all")
    p.add_argument("--seeds", default="0:5")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-name", default="strong_addon")
    args = p.parse_args()
    datasets = list(ADMET_DATASETS) if args.datasets == "all" else [d for d in args.datasets.split(",") if d]
    seeds = parse_seeds(args.seeds)

    out_dir = RESULTS_ROOT / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        for seed in seeds:
            out = out_dir / f"{dataset}_seed{seed:03d}.csv"
            if out.exists():
                continue
            try:
                pd.DataFrame(run_one(dataset, seed, args.device)).to_csv(out, index=False)
                print(f"[{args.device}] {dataset}_seed{seed:03d} done", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[{args.device}] {dataset}_seed{seed:03d} FAIL: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
