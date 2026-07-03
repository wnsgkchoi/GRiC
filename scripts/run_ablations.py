#!/usr/bin/env python
"""Mechanism / design-choice ablations supporting the Discussion (train+valid, GCN, lambda=3000).

  A  regularization decoupling: how much of a tuned concat readout's prediction comes from the
     GNN block, at its validation-selected strength, vs n_train (concat regularizes the GNN
     away in small data; GRiC fixes the GNN coefficient at 1).
  B  probability-space (+clip) vs logit-space additive correction (classification): metric + calibration.
  C  corrector family: ridge vs low-rank PLS (is the simple full-rank linear ridge competitive?).
  D  leakage control: residual target from the GNN's out-of-fold vs in-sample train prediction.

Writes results/tables/ablation_{A,BCD}.csv and prints summaries.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402

from recap.baselines.readouts import predict_label, tuned_linear_full  # noqa: E402
from recap.correction.residual import (apply_additive, apply_logit, huber_corrector,  # noqa: E402
                                       lasso_corrector, pls_corrector, residual_target, ridge_corrector)
from recap.data.datasets import ADMET_DATASETS  # noqa: E402
from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task  # noqa: E402
from recap.eval.calibration import brier_score, ece, nll  # noqa: E402
from recap.eval.metrics import aligned, score_metric  # noqa: E402
from recap.preprocess.manual import preprocess_encoder, preprocess_manual  # noqa: E402
from recap.paths import RESULTS_ROOT  # noqa: E402

SEEDS = [1, 2, 3, 4, 5]
LAM = 3000.0
CLIP = 1e-6


def _gnn_share(x_h, x_m, w_h, w_m):
    """Fraction of the linear predictor's spread (on test) coming from the GNN block."""
    c_h, c_m = x_h @ w_h, x_m @ w_m
    sh, sm = float(np.std(c_h)), float(np.std(c_m))
    return sh / (sh + sm + 1e-12)


def compute(datasets):
    rowsA, rowsBCD = [], []
    for ds in datasets:
        metric, task = metric_and_task(ds)
        nh = 128
        accA = []
        accB = {k: [] for k in ["clip_metric", "logit_metric", "clip_brier", "logit_brier", "clip_ece", "logit_ece"]}
        accC = {k: [] for k in ["ridge", "pls"]}
        accD = {"oof": [], "insample": []}
        ntr = 0
        for s in SEEDS:
            sp = load_split(ds, s); y = load_labels(ds, sp).astype(float)
            tr = sp["split"].to_numpy() == "train"; va = sp["split"].to_numpy() == "valid"
            te = sp["split"].to_numpy() == "test"; trval = tr | va
            ntr = int(trval.sum())
            hs, oofs, fins = load_gnn_cache("gcn", ds, s, sp)        # train-only (selection)
            ht, ooft, fint = load_gnn_cache("gcn_tv", ds, s, sp)     # train+valid (refit)
            if task == "classification":
                for a in (oofs, fins, ooft, fint):
                    np.clip(a, CLIP, 1 - CLIP, out=a)
            hp_s = preprocess_encoder(hs, tr); hp_t = preprocess_encoder(ht, trval)
            m_s = preprocess_manual(load_features("all", ds, sp)[0], tr)
            m_t = preprocess_manual(load_features("all", ds, sp)[0], trval)

            # --- A: regularization decoupling (tuned concat's GNN share; subsample large fits,
            #        the GNN share is a model property robust to subsampling) ---
            tr_A, trval_A = tr, trval
            if int(trval.sum()) > 2500:
                rng = np.random.default_rng(s)
                ti, vi = np.flatnonzero(tr), np.flatnonzero(trval)
                tr_A = np.zeros(len(y), bool); tr_A[np.sort(rng.choice(ti, min(2000, len(ti)), replace=False))] = True
                trval_A = np.zeros(len(y), bool); trval_A[np.sort(rng.choice(vi, 2500, replace=False))] = True
            _p, param = tuned_linear_full(np.concatenate([hp_s, m_s], 1), y, tr_A, va, task, metric, s)
            Xtr = np.concatenate([hp_t, m_t], 1)
            if task == "regression":
                mdl = Ridge(alpha=param).fit(Xtr[trval_A], y[trval_A]); w = mdl.coef_
            else:
                mdl = LogisticRegression(C=param, max_iter=1000).fit(Xtr[trval_A], y[trval_A].astype(int)); w = mdl.coef_.ravel()
            accA.append(_gnn_share(hp_t[te], m_t[te], w[:nh], w[nh:]))

            # residual (train+valid, OOF) for B/C/D
            resid = residual_target(y[trval], ooft[trval])

            # --- B: prob-space+clip vs logit-space (classification only) ---
            if task == "classification":
                corr = ridge_corrector(m_t, trval, resid, LAM, s + 101)[1]
                p_clip = apply_additive(fint, corr, 1.0, task)
                p_logit = apply_logit(fint, corr, 1.0)
                yi = y[te].astype(int)
                accB["clip_metric"].append(score_metric(y[te], p_clip[te], metric))
                accB["logit_metric"].append(score_metric(y[te], p_logit[te], metric))
                accB["clip_brier"].append(brier_score(yi, p_clip[te])); accB["logit_brier"].append(brier_score(yi, p_logit[te]))
                accB["clip_ece"].append(ece(yi, p_clip[te])); accB["logit_ece"].append(ece(yi, p_logit[te]))

            # --- C: corrector family (ridge vs low-rank PLS vs sparse lasso; huber is run
            #        separately on heavy-tail regression endpoints, where robustness matters) ---
            for name, corr in [("ridge", ridge_corrector(m_t, trval, resid, LAM, s + 101)[1]),
                               ("pls", pls_corrector(m_t, trval, resid, 4, s + 101)[1])]:
                accC[name].append(score_metric(y[te], apply_additive(fint, corr, 1.0, task)[te], metric))

            # --- D: leakage control (OOF vs in-sample residual target) ---
            corr_oof = ridge_corrector(m_t, trval, resid, LAM, s + 101)[1]
            resid_in = residual_target(y[trval], fint[trval])  # in-sample (leaky) GNN prediction
            corr_in = ridge_corrector(m_t, trval, resid_in, LAM, s + 101)[1]
            accD["oof"].append(score_metric(y[te], apply_additive(fint, corr_oof, 1.0, task)[te], metric))
            accD["insample"].append(score_metric(y[te], apply_additive(fint, corr_in, 1.0, task)[te], metric))

        rowsA.append(dict(dataset=ds, task=task, n_train=ntr, concat_gnn_share=float(np.mean(accA))))
        r = dict(dataset=ds, task=task, metric=metric, n_train=ntr)
        for k, v in {**accC, **accD}.items():
            r[k] = float(np.mean(v))
        if accB["clip_metric"]:
            for k, v in accB.items():
                r[k] = float(np.mean(v))
        rowsBCD.append(r)
        print(f"{ds:32s} gnn_share={np.mean(accA):.3f}", flush=True)
    return rowsA, rowsBCD


def summarize():
    A = pd.read_csv(RESULTS_ROOT / "tables" / "ablation_A_regdecoupling.csv")
    BCD = pd.read_csv(RESULTS_ROOT / "tables" / "ablation_BCD.csv")
    print("\n=== A: regularization decoupling — tuned concat's GNN share vs n_train ===")
    rho, p = spearmanr(A.n_train, A.concat_gnn_share)
    print(f"  mean GNN share = {A.concat_gnn_share.mean():.3f}; Spearman(n_train, share) = {rho:+.3f} (p={p:.3f})")
    print(f"  small (n<1000) share = {A[A.n_train<1000].concat_gnn_share.mean():.3f}  |  large share = {A[A.n_train>=1000].concat_gnn_share.mean():.3f}")
    print("  (GRiC's GNN coefficient is fixed at 1 by construction.)")

    print("\n=== C: corrector family — mean aligned (higher=better) ===")
    for k in ["ridge", "pls"]:
        print(f"  {k:6s} {np.mean([aligned(v, m) for v, m in zip(BCD[k], BCD.metric)]):+.4f}")

    print("\n=== D: leakage control — OOF vs in-sample residual target (aligned) ===")
    d = np.array([aligned(o, m) - aligned(i, m) for o, i, m in zip(BCD['oof'], BCD['insample'], BCD.metric)])
    print(f"  mean(OOF - in-sample) = {d.mean():+.4f}; OOF better on {int((d>0).sum())}/{len(d)}")

    clf = BCD.dropna(subset=["clip_metric"])
    print("\n=== B: prob-space+clip vs logit-space (classification) ===")
    print(f"  metric: clip {clf.clip_metric.mean():.4f} vs logit {clf.logit_metric.mean():.4f}")
    print(f"  Brier (lower better): clip {clf.clip_brier.mean():.4f} vs logit {clf.logit_brier.mean():.4f}")
    print(f"  ECE   (lower better): clip {clf.clip_ece.mean():.4f} vs logit {clf.logit_ece.mean():.4f}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="all")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    tdir = RESULTS_ROOT / "tables"; tdir.mkdir(parents=True, exist_ok=True)
    if a.merge:
        A = pd.concat([pd.read_csv(p) for p in sorted(tdir.glob("ablation_A_part*.csv"))], ignore_index=True)
        BCD = pd.concat([pd.read_csv(p) for p in sorted(tdir.glob("ablation_BCD_part*.csv"))], ignore_index=True)
        A.to_csv(tdir / "ablation_A_regdecoupling.csv", index=False)
        BCD.to_csv(tdir / "ablation_BCD.csv", index=False)
        summarize()
        return 0
    datasets = list(ADMET_DATASETS) if a.datasets == "all" else [d for d in a.datasets.split(",") if d]
    rowsA, rowsBCD = compute(datasets)
    pd.DataFrame(rowsA).to_csv(tdir / f"ablation_A_part{a.suffix}.csv", index=False)
    pd.DataFrame(rowsBCD).to_csv(tdir / f"ablation_BCD_part{a.suffix}.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
