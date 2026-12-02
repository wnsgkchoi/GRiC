#!/usr/bin/env python
"""Nonlinear residual-corrector probe: ridge (= GRiC) vs an untuned kernel-ridge corrector.

For every endpoint and seed we reuse the gcn_tv cache (fixed GCN, K=3 out-of-fold
predictions) and fit two correctors to the same out-of-fold residual: the linear ridge of GRiC
(alpha=3000) and an RBF kernel ridge (alpha=1, gamma by the median heuristic -- a data-driven default,
not per-endpoint tuning). Both corrections are added to the full-data encoder and clipped; we score
the official TDC metric on the held-out test set. This delineates where a nonlinear corrector helps
without introducing per-dataset tuning or a gradient-boosted (MapLight-like) model. CPU only.
Writes results/tables/corrector_probe.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.kernel_ridge import KernelRidge  # noqa: E402
from sklearn.metrics import pairwise_distances  # noqa: E402

from recap.data.datasets import ADMET_DATASETS, parse_datasets, parse_seeds  # noqa: E402
from recap.data.loaders import (load_features, load_gnn_cache, load_labels, load_split,  # noqa: E402
                                metric_and_task)
from recap.preprocess.manual import preprocess_manual  # noqa: E402
from recap.correction.residual import apply_additive, residual_target, ridge_corrector  # noqa: E402
from recap.eval.metrics import score_metric  # noqa: E402
from recap.paths import RESULTS_ROOT  # noqa: E402

OUT = RESULTS_ROOT / "tables" / "corrector_probe.csv"
LAM, CLIP, SEEDS = 3000.0, 1e-6, [1, 2, 3, 4, 5]


def _gamma_median(X, seed=0, cap=1000):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(cap, len(X)), replace=False)
    d2 = pairwise_distances(X[idx], metric="sqeuclidean")
    med = np.median(d2[np.triu_indices_from(d2, k=1)])
    return 1.0 / med if med > 0 else 1.0 / X.shape[1]


def run_one(ds, seed):
    metric, task = metric_and_task(ds)
    sp = load_split(ds, seed)
    y = load_labels(ds, sp).astype(np.float32)
    spl = sp["split"].to_numpy()
    trm = np.isin(spl, ("train", "valid"))
    tem = spl == "test"
    _h, oof, fint = load_gnn_cache("gcn_tv", ds, seed, sp)
    oof = oof.astype(np.float32).copy()
    fint = fint.astype(np.float32).copy()
    if task == "classification":
        np.clip(oof, CLIP, 1 - CLIP, out=oof)
        np.clip(fint, CLIP, 1 - CLIP, out=fint)
    feats = preprocess_manual(load_features("all", ds, sp)[0], trm)
    resid = residual_target(y[trm], oof[trm])
    # linear ridge corrector (= GRiC)
    corr_ridge = ridge_corrector(feats, trm, resid, LAM, seed + 101)[1]
    pred_ridge = apply_additive(fint, corr_ridge, 1.0, task)
    # untuned RBF kernel-ridge corrector
    Xtr = feats[trm]
    krr = KernelRidge(kernel="rbf", alpha=1.0, gamma=_gamma_median(Xtr, seed)).fit(Xtr, resid)
    corr_krr = krr.predict(feats).astype(np.float32)
    pred_krr = apply_additive(fint, corr_krr, 1.0, task)
    return dict(dataset=ds, seed=seed, metric=metric, task=task,
                ridge=float(score_metric(y[tem], pred_ridge[tem], metric)),
                krr=float(score_metric(y[tem], pred_krr[tem], metric)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(ADMET_DATASETS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = ap.parse_args()
    failed = False
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        done = {(r.dataset, int(r.seed)) for r in pd.read_csv(OUT).itertuples()}
    for ds in parse_datasets(args.datasets):
        for seed in parse_seeds(args.seeds):
            if (ds, seed) in done:
                continue
            try:
                r = run_one(ds, seed)
                pd.DataFrame([r]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
                print(f"{ds} seed{seed}: ridge={r['ridge']:.3f} krr={r['krr']:.3f}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed = True
                print(f"FAIL {ds} seed{seed}: {type(e).__name__}: {e}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
