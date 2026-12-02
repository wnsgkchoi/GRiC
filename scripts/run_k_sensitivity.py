#!/usr/bin/env python
"""Cross-fitting K sensitivity (K in {3,5,10}) and a test-time K-ensemble ablation for GRiC.

For each (dataset, seed, K): train K out-of-fold GCN models on train+valid, recording both the OOF
predictions on train (the residual target) and each fold's predictions on the test set; fit the ridge
corrector to the OOF residual; and score two test-time bases:
  recap     = f_full(test) + g(m)       -- standard GRiC; f_full reused from the gcn_tv cache.
  recap_ens = mean_k f_k(test) + g(m)   -- encoder matched to the OOF residual target g was fit on.
Resumable: one row per (dataset, seed, K). Reads the gcn_tv cache; trains only fold models.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from recap.encoders.gnn import GnnConfig, _fit_model, _mol_to_graph, _predict, _splitter  # noqa: E402
from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import (load_features, load_gnn_cache, load_labels, load_split,  # noqa: E402
                                metric_and_task)
from recap.preprocess.manual import preprocess_manual  # noqa: E402
from recap.correction.residual import apply_additive, residual_target, ridge_corrector  # noqa: E402
from recap.eval.metrics import score_metric  # noqa: E402
from recap.paths import RESULTS_ROOT  # noqa: E402

SUBSET = ["dili", "hia_hou", "bioavailability_ma", "cyp2c9_substrate_carbonmangels",
          "bbb_martins", "pgp_broccatelli", "cyp3a4_veith", "solubility_aqsoldb"]
KS = [3, 5, 10]
LAM, CLIP = 3000.0, 1e-6


def _seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_ds_seed(ds, seed, device, done, out):
    metric, task = metric_and_task(ds)
    sp = load_split(ds, seed)
    y = load_labels(ds, sp).astype(np.float32)
    spl = sp["split"].to_numpy()
    trm = np.isin(spl, ("train", "valid"))   # boolean masks (ridge/preprocess expect these)
    tem = spl == "test"
    tri = np.flatnonzero(trm)                 # integer indices (GNN fit/predict take these)
    tei = np.flatnonzero(tem)
    graphs = [_mol_to_graph(s, v) for s, v in zip(sp["drug"], y)]
    feats = preprocess_manual(load_features("all", ds, sp)[0], trm)
    _h, _ooftc, fint = load_gnn_cache("gcn_tv", ds, seed, sp)
    fint = fint.astype(np.float32).copy()
    if task == "classification":
        np.clip(fint, CLIP, 1 - CLIP, out=fint)

    for K in KS:
        if (ds, seed, K) in done:
            continue
        _seed_all(seed)
        cfg = GnnConfig(dataset=ds, seed=seed, fit_on="trainval", oof_folds=K, device=device)
        oof = np.full(len(y), np.nan, np.float32)
        test_fold = []
        for fit_pos, hold_pos in _splitter(y[trm], task, seed, K).split(np.zeros(int(trm.sum())), y[trm]):
            model = _fit_model(graphs, tri[fit_pos], cfg, task)
            oof[tri[hold_pos]] = _predict(model, graphs, tri[hold_pos], cfg, task)
            test_fold.append(_predict(model, graphs, tei, cfg, task))
        ens_test = np.mean(test_fold, axis=0)
        if task == "classification":
            np.clip(oof, CLIP, 1 - CLIP, out=oof)
            np.clip(ens_test, CLIP, 1 - CLIP, out=ens_test)
        resid = residual_target(y[trm], oof[trm])
        corr = ridge_corrector(feats, trm, resid, LAM, seed + 101)[1]
        pred_full = apply_additive(fint, corr, 1.0, task)
        base_ens = fint.copy()
        base_ens[tei] = ens_test
        pred_ens = apply_additive(base_ens, corr, 1.0, task)
        row = dict(dataset=ds, seed=seed, K=K, n_train=int(trm.sum()), metric=metric, task=task,
                   recap=float(score_metric(y[tem], pred_full[tem], metric)),
                   recap_ens=float(score_metric(y[tem], pred_ens[tem], metric)))
        pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"[{device}] {ds} seed{seed} K{K:2d}: recap={row['recap']:.3f} ens={row['recap_ens']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--datasets", default=",".join(SUBSET))
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--out", default=str(RESULTS_ROOT / "tables" / "k_sensitivity.csv"))
    args = ap.parse_args()
    failed = False
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        d = pd.read_csv(out)
        done = {(r.dataset, int(r.seed), int(r.K)) for r in d.itertuples()}
    for ds in parse_datasets(args.datasets):
        for seed in parse_seeds(args.seeds):
            try:
                run_ds_seed(ds, seed, args.device, done, out)
            except Exception as e:  # noqa: BLE001
                failed = True
                print(f"[{args.device}] FAIL {ds} seed{seed}: {type(e).__name__}: {e}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
