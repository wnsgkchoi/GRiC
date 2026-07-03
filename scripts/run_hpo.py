#!/usr/bin/env python
"""Ridge-penalty (lambda) sensitivity sweep -- the experiment behind Figure 6 and Figure S5.

Sweeps lambda over orders of magnitude on the fixed GCN (beta fixed at 1), scoring the test set per
endpoint, and writes the committed diagnostic table results/tables/hpo_lambda.csv. This is a
single-seed (seed 1) design-sensitivity diagnostic: GRiC fixes lambda=3000 a priori, so the sweep
documents insensitivity rather than selecting a value. The figure is rendered separately by
scripts/paper/build_hpo_figure.py (which reads this CSV).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from recap.data.datasets import ADMET_DATASETS  # noqa: E402
from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task  # noqa: E402
from recap.preprocess.manual import preprocess_manual  # noqa: E402
from recap.correction.residual import apply_additive, residual_target, ridge_corrector  # noqa: E402
from recap.eval.metrics import score_metric  # noqa: E402
from recap.paths import RESULTS_ROOT  # noqa: E402

TDIR = RESULTS_ROOT / "tables"
LAMBDAS = [30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0]
CLIP, SEEDS = 1e-6, [1]


def sweep():
    rows = []
    for ds in ADMET_DATASETS:
        metric, task = metric_and_task(ds)
        per_lam = {lam: [] for lam in LAMBDAS}
        for s in SEEDS:
            sp = load_split(ds, s)
            y = load_labels(ds, sp).astype(float)
            tr = sp["split"].to_numpy() == "train"
            va = sp["split"].to_numpy() == "valid"
            te = sp["split"].to_numpy() == "test"
            trval = tr | va
            _ht, ooft, fint = load_gnn_cache("gcn_tv", ds, s, sp)
            if task == "classification":
                for a in (ooft, fint):
                    np.clip(a, CLIP, 1 - CLIP, out=a)
            m_t = preprocess_manual(load_features("all", ds, sp)[0], trval)
            resid = residual_target(y[trval], ooft[trval])
            for lam in LAMBDAS:
                corr = ridge_corrector(m_t, trval, resid, lam, s + 101)[1]
                pred = apply_additive(fint, corr, 1.0, task)
                per_lam[lam].append(score_metric(y[te], pred[te], metric))
        for lam in LAMBDAS:
            rows.append(dict(dataset=ds, metric=metric, task=task, lam=lam,
                             value=float(np.mean(per_lam[lam]))))
        print(f"{ds:32s} swept", flush=True)
    df = pd.DataFrame(rows)
    TDIR.mkdir(parents=True, exist_ok=True)
    out = TDIR / "hpo_lambda.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out}  ({len(df)} rows)")
    return df


if __name__ == "__main__":
    raise SystemExit(0 if sweep() is not None else 1)
