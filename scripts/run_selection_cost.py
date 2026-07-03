#!/usr/bin/env python
"""Selection cost: why GRiC survives small data because it spends no data on model selection.

One harness, three measurement vantage points on the same mechanism (subsample the fixed gcn_tv
cache, refit only the linear pieces, never retrain the GNN):

  TOP 1  winner's curse / over-fitting in model selection (Cawley-Talbot; Varma-Simon; Schneider).
         The tuned combiners select a regularization strength by arg-max-ing a noisy validation
         metric on a tiny split; we record the selected param (label-free) and the oracle regret
         (how much that selection loses against the test-best grid value). GRiC selects nothing.

  TOP 2  estimated-weight vs fixed-weight combiner (forecast-combination puzzle; 1/N; stacking).
         The causal capstone: on the SAME subsample, run GRiC with the coefficient fixed
         (apply_additive, a=b=1) and freed (apply_learned_coef, learned a,b). Freeing the one
         fixed weight reproduces the collapse; we also record (a_hat, b_hat) for its variance vs n.

  TOP 3  effective degrees of freedom (ESL ridge trace; Efron optimism). The unifying scalar:
         GRiC's corrector df (closed-form ridge trace, search-df = 0, base-coef df = 0) vs each
         combiner's fitting df at its selected strength. GRiC fits the fewest df on scarce labels.

CPU only. Writes results/tables/selection_cost.csv (one row per dataset x size x draw).
"""

from __future__ import annotations

import argparse
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
import pandas as pd  # noqa: E402

from recap.baselines.readouts import (LOGISTIC_CS, RIDGE_ALPHAS, make_label_estimator,  # noqa: E402
                                      predict_label, stacking_input)
from recap.correction.residual import (apply_additive, apply_learned_coef, residual_target,  # noqa: E402
                                       ridge_corrector)
from recap.data.loaders import (load_features, load_gnn_cache, load_labels, load_split,  # noqa: E402
                                metric_and_task)
from recap.eval.metrics import aligned, score_metric  # noqa: E402
from recap.preprocess.manual import preprocess_encoder, preprocess_manual  # noqa: E402
from recap.paths import RESULTS_ROOT  # noqa: E402

OUT = RESULTS_ROOT / "tables" / "selection_cost.csv"
LAM, CLIP, GSEED = 3000.0, 1e-6, 1
SIZES = [100, 200, 400, 800, 1600, 3200]
DRAWS = 8
DATASETS = ["solubility_aqsoldb", "lipophilicity_astrazeneca", "ppbr_az", "ld50_zhu",
            "cyp3a4_veith", "cyp2c9_veith", "ames", "bbb_martins"]


def _ctx(ds):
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
    m = preprocess_manual(load_features("all", ds, sp)[0], trval)
    hp = preprocess_encoder(h, trval)
    return dict(ds=ds, metric=metric, task=task, y=y, te=te, oof=oof, fin=fin, m=m, hp=hp,
                pool=np.flatnonzero(trval))


def _ridge_df(Xfit, alpha):
    """Effective df of ridge regression: sum d_j^2/(d_j^2+alpha) on the centered fit design."""
    Xc = Xfit - Xfit.mean(0)
    s = np.linalg.svd(Xc, compute_uv=False)
    return float(np.sum(s ** 2 / (s ** 2 + alpha)))


def _logistic_df(Xfit, yfit, C):
    """IRLS-weighted effective df of L2 logistic regression at the fitted probabilities (approx)."""
    mdl = make_label_estimator("classification", C=C).fit(Xfit, yfit)
    p = mdl.predict_proba(Xfit)[:, 1]
    w = np.sqrt(np.clip(p * (1 - p), 1e-9, None))
    Xw = (Xfit - Xfit.mean(0)) * w[:, None]
    s = np.linalg.svd(Xw, compute_uv=False)
    return float(np.sum(s ** 2 / (s ** 2 + 1.0 / C)))


def _df_at(X, y, fitm, param, task):
    if task == "regression":
        return _ridge_df(X[fitm], param)
    return _logistic_df(X[fitm], y[fitm].astype(int), param)


def _select_oracle(X, y, fitm, valm, te, task, metric):
    """Fit each grid value on fitm; return selected param (val-best), its aligned test score,
    the oracle (test-best) aligned test score, and the fitting df at the selected param.

    selected = what the validation metric picks; oracle = what peeking at the test would pick;
    the gap is the winner's-curse cost the selection pays, large when the validation split is tiny.
    """
    grid = RIDGE_ALPHAS if task == "regression" else LOGISTIC_CS
    if task == "classification" and np.unique(y[fitm].astype(int)).shape[0] < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")
    best_val, sel_param, sel_test, oracle_test = -np.inf, grid[0], -np.inf, -np.inf
    for param in grid:
        kw = {"alpha": param} if task == "regression" else {"C": param}
        mdl = make_label_estimator(task, **kw).fit(X[fitm], y[fitm])
        pred = predict_label(mdl, X, task)
        v = aligned(score_metric(y[valm], pred[valm], metric), metric)
        t = aligned(score_metric(y[te], pred[te], metric), metric)
        if v > best_val:
            best_val, sel_param, sel_test = v, param, t
        oracle_test = max(oracle_test, t)
    return float(sel_param), float(sel_test), float(oracle_test), _df_at(X, y, fitm, sel_param, task)


def _point(c, N, draw):
    y, te, oof, fin, m, hp, task, metric = (c["y"], c["te"], c["oof"], c["fin"], c["m"], c["hp"],
                                            c["task"], c["metric"])
    rng = np.random.default_rng(zlib.crc32(f"{c['ds']}|{N}|{draw}".encode()))
    S = rng.choice(c["pool"], size=N, replace=False)
    nfull = np.zeros(len(y), bool); nfull[S] = True            # GRiC fits on all of S
    perm = rng.permutation(S); cut = int(0.75 * N)
    fitm = np.zeros(len(y), bool); fitm[perm[:cut]] = True      # tuned: fit set
    valm = np.zeros(len(y), bool); valm[perm[cut:]] = True      # tuned: selection set
    aln = lambda p: aligned(score_metric(y[te], p[te], metric), metric)  # noqa: E731
    out = {"dataset": c["ds"], "metric": metric, "task": task, "size": N, "draw": draw}

    # TOP 1: selection instability + oracle regret, for the two tuned combiners
    concat = np.concatenate([hp, m], 1)
    stack = stacking_input(m, oof, fin, fitm)
    for name, X in (("concat", concat), ("stack", stack)):
        sp, st, ot, df = _select_oracle(X, y, fitm, valm, te, task, metric)
        out[f"{name}_selparam"] = sp                 # selected strength (label-free instability)
        out[f"{name}_sel_test"] = st                 # aligned test at the selected strength
        out[f"{name}_oracle_test"] = ot              # aligned test at the test-best strength
        out[f"{name}_regret"] = ot - st              # winner's-curse cost (>=0)
        out[f"{name}_overtune"] = float(st < ot - 1e-9)
        out[f"{name}_df"] = df                        # fitting df at the selected strength

    # TOP 2: fixed vs freed coefficient (causal capstone) on the GRiC corrector fit on all of S
    r = residual_target(y[nfull], oof[nfull])
    corr_oof, corr_full = ridge_corrector(m, nfull, r, LAM, draw + 7)
    out["gric_fixed_test"] = aln(apply_additive(fin, corr_full, 1.0, task))
    out["gric_freed_test"] = aln(apply_learned_coef(oof, corr_oof, fin, corr_full, y[nfull], nfull, task))
    ab = LinearRegression().fit(np.column_stack([oof[nfull], corr_oof[nfull]]), y[nfull]).coef_
    out["coef_base"], out["coef_corr"] = float(ab[0]), float(ab[1])  # a_hat, b_hat

    # TOP 3: GRiC corrector effective df (search df = 0, base-coef df = 0 by construction)
    out["gric_df"] = _ridge_df(m[nfull], LAM)
    return out


def _dataset(ds):
    c = _ctx(ds)
    rows = [_point(c, N, d) for N in SIZES if N <= len(c["pool"]) for d in range(DRAWS)]
    print(f"done {ds} ({len(rows)} points, pool={len(c['pool'])})", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for fut in as_completed([ex.submit(_dataset, ds) for ds in args.datasets.split(",")]):
            try:
                rows.extend(fut.result())
            except Exception as e:  # noqa: BLE001
                import traceback
                print(f"FAIL: {type(e).__name__}: {e}\n{traceback.format_exc()}", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
