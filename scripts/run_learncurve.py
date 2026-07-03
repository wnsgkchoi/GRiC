#!/usr/bin/env python
"""Subsampling learning curve, isolating the combination operator's sample efficiency.

WHY analysis: GRiC keeps a fixed GNN and a tuning-free, fixed-coefficient ridge, so it has nothing
to overfit on scarce data; the tuned combiners (Concat, Stacking) and Manual-only each select a
regularization strength on a validation split and must spend data on it. Here we hold the GNN and
the feature standardization FIXED and subsample only the set of molecules the operator is fit on,
then score the official TDC metric on the held-out test set. As the subsample shrinks, the tuned
combiners overfit and fall below a plain descriptor model, while GRiC degrades gracefully.

CPU only (reuses the gcn_tv cache). Writes results/tables/learncurve.csv.
"""

from __future__ import annotations

import argparse
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from recap.baselines.readouts import stacking_input, tuned_linear_full  # noqa: E402
from recap.correction.residual import apply_additive, residual_target, ridge_corrector  # noqa: E402
from recap.data.loaders import (load_features, load_gnn_cache, load_labels, load_split,  # noqa: E402
                                metric_and_task)
from recap.eval.metrics import score_metric  # noqa: E402
from recap.preprocess.manual import preprocess_encoder, preprocess_manual  # noqa: E402
from recap.paths import RESULTS_ROOT  # noqa: E402

OUT = RESULTS_ROOT / "tables" / "learncurve.csv"
LAM, CLIP, GSEED = 3000.0, 1e-6, 1
SIZES = [100, 200, 400, 800, 1600, 3200]
DRAWS = 5
# size-spanning subset with room to subsample down (mix of clf/reg, metrics)
DATASETS = ["solubility_aqsoldb", "lipophilicity_astrazeneca", "ppbr_az", "ld50_zhu",
            "cyp3a4_veith", "cyp2c9_veith", "ames", "bbb_martins"]


def _ctx(ds):
    """Fixed GNN + features for one dataset (seed GSEED): returns everything but the subsample."""
    sp = load_split(ds, GSEED)
    metric, task = metric_and_task(ds)
    y = load_labels(ds, sp).astype(np.float64)
    spl = sp["split"].to_numpy()
    trval = np.isin(spl, ("train", "valid"))
    te = spl == "test"
    h, oof, fin = load_gnn_cache("gcn_tv", ds, GSEED, sp)
    oof, fin = oof.astype(np.float64).copy(), fin.astype(np.float64).copy()
    if task == "classification":
        np.clip(oof, CLIP, 1 - CLIP, out=oof)
        np.clip(fin, CLIP, 1 - CLIP, out=fin)
    m = preprocess_manual(load_features("all", ds, sp)[0], trval)   # standardize on full trainval (fixed)
    hp = preprocess_encoder(h, trval)
    return dict(metric=metric, task=task, y=y, trval=trval, te=te, oof=oof, fin=fin, m=m, hp=hp,
                pool=np.flatnonzero(trval))


def _point(c, N, draw):
    """One (size, draw): fit each operator on the subsample, score the fixed test set."""
    y, te, oof, fin, m, hp, task, metric = (c["y"], c["te"], c["oof"], c["fin"], c["m"], c["hp"],
                                            c["task"], c["metric"])
    rng = np.random.default_rng(zlib.crc32(f"{c['ds']}|{N}|{draw}".encode()))
    S = rng.choice(c["pool"], size=N, replace=False)
    nfull = np.zeros(len(y), bool); nfull[S] = True                 # GRiC fits on all of S
    perm = rng.permutation(S); cut = int(0.75 * N)
    fitm = np.zeros(len(y), bool); fitm[perm[:cut]] = True          # tuned: fit set
    valm = np.zeros(len(y), bool); valm[perm[cut:]] = True          # tuned: selection set
    out = {}
    r = residual_target(y[nfull], oof[nfull])
    corr = ridge_corrector(m, nfull, r, LAM, draw + 7)[1]
    out["GRiC"] = float(score_metric(y[te], apply_additive(fin, corr, 1.0, task)[te], metric))
    out["Manual"] = float(score_metric(y[te], tuned_linear_full(m, y, fitm, valm, task, metric, draw)[0][te], metric))
    out["Concat"] = float(score_metric(
        y[te], tuned_linear_full(np.concatenate([hp, m], 1), y, fitm, valm, task, metric, draw)[0][te], metric))
    sx = stacking_input(m, oof, fin, fitm)
    out["Stacking"] = float(score_metric(y[te], tuned_linear_full(sx, y, fitm, valm, task, metric, draw)[0][te], metric))
    return dict(dataset=c["ds"], metric=metric, task=task, size=N, draw=draw, **out)


def _dataset(ds):
    c = _ctx(ds); c["ds"] = ds
    rows = []
    for N in SIZES:
        if N > len(c["pool"]):
            continue
        for d in range(DRAWS):
            rows.append(_point(c, N, d))
    print(f"done {ds} ({len(rows)} points, pool={len(c['pool'])})", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    dsets = args.datasets.split(",")
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for fut in as_completed([ex.submit(_dataset, ds) for ds in dsets]):
            try:
                rows.extend(fut.result())
            except Exception as e:  # noqa: BLE001
                print(f"FAIL: {type(e).__name__}: {e}", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
