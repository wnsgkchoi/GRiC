#!/usr/bin/env python
"""Recovery decomposition for the 'Behavior of the correction' figure (panels a+b), per classification
endpoint. Built on build_trainval_preds (same fixed-GCN predictions as mechanism.py).

For each test sample we label which single-source base is correct: both (GNN-only and Manual-only),
Manual-only, GNN-only, or neither. Panel (a) = per method, the fraction of the test set it recovers,
split by source, with the Oracle (union of the two bases) as the ceiling. Panel (b) = on the cells
where exactly one base is right, the fraction each method recovers (x = GNN-only cells, y = Manual-only
cells). NOTE: P.te is a boolean MASK, so the test count is len(P.labels[te]) (= te.sum()), not len(te).

Writes results/tables/decomp_recovery_<dataset>.json per endpoint and prints a ranking by how clearly
GRiC separates from the combiners (for choosing the main-text vs supplement vs excluded datasets).
"""

from __future__ import annotations

import argparse

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from recap.experiments.trainval import build_trainval_preds  # noqa: E402
from recap.paths import RESULTS_ROOT  # noqa: E402

TDIR = RESULTS_ROOT / "tables"
METHODS = ["gnn_only", "manual_only", "concat_tuned", "weighted_ensemble", "stacking_tuned", "recap"]
COMB = ["concat_tuned", "weighted_ensemble", "stacking_tuned"]


def one(ds, seeds=(1, 2, 3, 4, 5)):
    A = {v: dict(sh=0, man=0, gnn=0) for v in METHODS}
    T = dict(N=0, shared=0, man=0, gnn=0)
    RB = {v: dict(rn=0, rh=0, tn=0, th=0) for v in METHODS}
    for seed in seeds:
        P = build_trainval_preds(ds, seed, residual_source="oof")
        if P.task != "classification":
            return None
        te = P.te
        yt = P.labels[te].astype(int)           # the test subset (te is a boolean mask)
        g = (P.preds[("gnn_only", "trainval")][te] >= 0.5).astype(int) == yt
        m = (P.preds[("manual_only", "trainval")][te] >= 0.5).astype(int) == yt
        sh, mo, go = g & m, (~g) & m, g & (~m)
        T["N"] += len(yt); T["shared"] += int(sh.sum()); T["man"] += int(mo.sum()); T["gnn"] += int(go.sum())
        for v in METHODS:
            ok = (P.preds[(v, "trainval")][te] >= 0.5).astype(int) == yt
            A[v]["sh"] += int((ok & sh).sum()); A[v]["man"] += int((ok & mo).sum()); A[v]["gnn"] += int((ok & go).sum())
            RB[v]["rn"] += int(mo.sum()); RB[v]["rh"] += int((ok & mo).sum())
            RB[v]["tn"] += int(go.sum()); RB[v]["th"] += int((ok & go).sum())
    N = T["N"]
    return dict(
        dataset=ds, N=N, oracle=round((T["shared"] + T["man"] + T["gnn"]) / N, 4),
        base=dict(shared=round(T["shared"] / N, 4), man_only=round(T["man"] / N, 4), gnn_only=round(T["gnn"] / N, 4)),
        panel_a={v: dict(sh=round(A[v]["sh"] / N, 4), man=round(A[v]["man"] / N, 4),
                         gnn=round(A[v]["gnn"] / N, 4),
                         total=round((A[v]["sh"] + A[v]["man"] + A[v]["gnn"]) / N, 4)) for v in METHODS},
        panel_b={v: dict(x=round(RB[v]["th"] / RB[v]["tn"], 4) if RB[v]["tn"] else None,
                         y=round(RB[v]["rh"] / RB[v]["rn"], 4) if RB[v]["rn"] else None) for v in METHODS},
        cells=dict(gnn=T["gnn"], man=T["man"]))


def main():
    clf = sorted(pd.read_csv(TDIR / "instancewise_decomp.csv").query("task=='classification'").dataset.unique())
    rows = []
    for ds in clf:
        d = one(ds)
        if d is None:
            continue
        json.dump(d, open(TDIR / f"decomp_recovery_{ds}.json", "w"), indent=2)
        gx = d["panel_b"]["recap"]["x"]
        bestc = max((d["panel_b"][v]["x"] or 0) for v in COMB)
        rows.append((ds, d["N"], d["oracle"], d["panel_a"]["recap"]["total"],
                     gx, d["panel_b"]["recap"]["y"], round((gx or 0) - bestc, 3),
                     d["cells"]["gnn"], d["cells"]["man"]))
        print(f"done {ds}", flush=True)
    print("\n=== ranking (adv = GRiC GNN-only-recovery minus best combiner; high adv + enough cells = clear) ===")
    print(f"{'dataset':30s} {'N':>6s} {'oracle':>6s} {'GRiC_tot':>8s} {'GRiC_x':>7s} {'GRiC_y':>7s} {'adv':>6s} {'gnn_c':>6s} {'man_c':>6s}")
    for r in sorted(rows, key=lambda r: -r[6]):
        print(f"{r[0]:30s} {r[1]:6d} {r[2]:6.3f} {r[3]:8.3f} {str(r[4]):>7s} {str(r[5]):>7s} {r[6]:6.3f} {r[7]:6d} {r[8]:6d}")
    return 0


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    raise SystemExit(main())
