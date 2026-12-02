"""Extract the GRiC corrector's fitted weights to make the additive correction inspectable.

For each endpoint the corrector g is a ridge model on standardized molecular features fit to the
fixed GCN's out-of-fold residual (the OOF control). Because the features are
standardized, the coefficient magnitude |w_j| ranks how strongly each feature drives the
correction. We average |w| and the signed w over the five manuscript seeds (the residual target
depends on the GNN training seed) and report the interpretable RDKit two-dimensional descriptor
block using the feature-family labels returned by the loader.

Output: results/tables/corrector_weights.csv
  columns: dataset, task, rank, feature, block, mean_w, mean_absw, frac_rdkit2d_top20
"""
from __future__ import annotations

import argparse

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from sklearn.linear_model import Ridge

from recap.correction.residual import residual_target
from recap.data.loaders import (
    load_features, load_gnn_cache, load_labels, load_split, metric_and_task,
)
from recap.paths import RESULTS_ROOT
from recap.preprocess.manual import preprocess_manual

OUT = RESULTS_ROOT / "tables" / "corrector_weights.csv"
ALPHA = 3000.0
SEEDS = range(1, 6)
CLIP = 1e-6

DATASETS = [
    "caco2_wang", "hia_hou", "pgp_broccatelli", "bioavailability_ma", "lipophilicity_astrazeneca",
    "solubility_aqsoldb", "bbb_martins", "ppbr_az", "vdss_lombardo", "cyp2d6_veith", "cyp3a4_veith",
    "cyp2c9_veith", "cyp2d6_substrate_carbonmangels", "cyp3a4_substrate_carbonmangels",
    "cyp2c9_substrate_carbonmangels", "clearance_microsome_az", "clearance_hepatocyte_az",
    "herg", "ames", "dili", "ld50_zhu", "half_life_obach",
]


def corrector_weights(dataset: str):
    """Return (feature_names, feature_groups, mean signed w, mean |w|) averaged over seeds."""
    ws = []
    names = None
    groups = None
    for seed in SEEDS:
        split = load_split(dataset, seed)
        labels = load_labels(dataset, split)
        _metric, task = metric_and_task(dataset)
        tr = split["split"].to_numpy() == "train"
        x, gp, nm = load_features("all", dataset, split)
        if names is None:
            names = nm
            groups = gp
        elif not np.array_equal(names, nm) or not np.array_equal(groups, gp):
            raise ValueError(f"Feature schema changed across seeds for {dataset}")
        manual = preprocess_manual(x, tr)
        _h, gnn_oof, _gnn_final = load_gnn_cache("gcn", dataset, seed, split)
        if task == "classification":
            gnn_oof = np.clip(gnn_oof, CLIP, 1.0 - CLIP)
        resid = residual_target(labels[tr].astype(np.float64), gnn_oof[tr])
        model = Ridge(alpha=ALPHA)
        model.fit(manual[tr], resid)
        ws.append(model.coef_.astype(np.float64))
    W = np.vstack(ws)
    return names, groups, W.mean(0), np.abs(W).mean(0)


def main() -> None:
    rows = []
    for ds in DATASETS:
        names, groups, mean_w, mean_absw = corrector_weights(ds)
        _metric, task = metric_and_task(ds)
        order = np.argsort(mean_absw)[::-1]
        is_rdkit = groups[order] == "rdkit2d"
        frac_top20 = float(is_rdkit[:20].mean())
        # report the top rdkit2d descriptors (interpretable), ranked among rdkit2d
        rd_order = [i for i in order if groups[i] == "rdkit2d"][:10]
        for rank, j in enumerate(rd_order, 1):
            rows.append(dict(
                dataset=ds, task=task, rank=rank, feature=str(names[j]), block="rdkit2d",
                mean_w=round(float(mean_w[j]), 6), mean_absw=round(float(mean_absw[j]), 6),
                frac_rdkit2d_top20=round(frac_top20, 3),
            ))
        top3 = ", ".join(f"{names[j]}({mean_w[j]:+.3f})" for j in rd_order[:3])
        print(f"{ds:34s} task={task:14s} rdkit2d-in-top20={frac_top20:.2f}  top: {top3}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
