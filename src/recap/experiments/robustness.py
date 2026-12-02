"""RQ5 backbone robustness: GRiC on a range of frozen GNN backbones (weak GCN ->
strong molecule-specific encoders). Shows (a) GRiC's gain over its own backbone shrinks
as the backbone strengthens, and (b) cheap GCN+GRiC vs each strong backbone *alone*.

Train-only, seeds 0-4 (the robustness caches were built on seeds 0-4), 22 endpoints.
Per (dataset, seed, backbone): gnn_only, recap (fixed lambda=3000), recap_valtuned.
"""

from __future__ import annotations

import numpy as np

from recap.correction.residual import apply_additive, fitting_scores, residual_target, ridge_corrector
from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task
from recap.eval.metrics import score_all, score_metric
from recap.experiments.valtuned import select_lambda_beta
from recap.preprocess.manual import preprocess_manual

DEFAULT_ALPHA, DEFAULT_BETA, CLIP = 3000.0, 1.0, 1e-6
BACKBONES = ("gcn", "gin", "gat", "sage", "gcn_wide", "attentivefp", "dmpnn", "gine_deep", "attentivefp_deep")
SEEDS = (0, 1, 2, 3, 4)


def run_robustness_one(dataset, seed, backbones=BACKBONES, block="all", *, residual_source="is") -> list[dict]:
    split = load_split(dataset, seed)
    labels = load_labels(dataset, split)
    metric, task = metric_and_task(dataset)
    tr = split["split"].to_numpy() == "train"
    va = split["split"].to_numpy() == "valid"
    te = split["split"].to_numpy() == "test"
    manual = preprocess_manual(load_features(block, dataset, split)[0], tr)
    y = labels.astype(np.float64)

    rows: list[dict] = []
    for bb in backbones:
        _h, oof, fin = load_gnn_cache(bb, dataset, seed, split,
                                      require_oof=residual_source == "oof", fit_on="train")
        fit_scores = fitting_scores(residual_source, fin, oof)
        if task == "classification":
            fit_scores, fin = np.clip(fit_scores, CLIP, 1 - CLIP), np.clip(fin, CLIP, 1 - CLIP)
        resid = residual_target(y[tr], fit_scores[tr])
        recap = apply_additive(fin, ridge_corrector(manual, tr, resid, DEFAULT_ALPHA, seed + 101)[1], DEFAULT_BETA, task)
        rv = select_lambda_beta(manual, tr, va, resid, fin, labels, task, metric, seed)[0]
        for name, pred in (("gnn_only", fin), ("recap", recap), ("recap_valtuned", rv)):
            rows.append({
                "dataset": dataset, "seed": seed, "backbone": bb, "variant": name,
                "residual_source": residual_source, "split": "test", "metric": metric, "task": task,
                "value": float(score_metric(labels[te], pred[te], metric)),
                **score_all(labels[te], pred[te], task),
            })
    return rows
