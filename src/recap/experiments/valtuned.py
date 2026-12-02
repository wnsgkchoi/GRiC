"""E8 (review 3.12): per-endpoint validation-tuned (lambda, beta) vs the fixed default.

For each (dataset, seed, block): grid-search the ridge corrector strength lambda and
the additive coefficient beta on the VALIDATION split, keep the validation-best, and
score it on test (recap_valtuned). Compare to the fixed default (lambda=3000, beta=1;
recap_fixed). If the fixed default sits within noise of the per-endpoint validation-
tuned variant, the single fixed default is robust -- this is the same symmetric tuning
move we grant the tuned-concat baseline, so "fixed" is a fair, not lucky, choice.

Same fixed cache / split / leakage protocol as primary; test scored once. The chosen
(lambda, beta) per endpoint is recorded so a stability summary can be built.
"""

from __future__ import annotations

import numpy as np

from recap.correction.residual import apply_additive, fitting_scores, residual_target, ridge_corrector
from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task
from recap.eval.metrics import aligned, score_metric
from recap.features.blocks import BLOCKS as ALL_BLOCKS
from recap.preprocess.manual import preprocess_manual

PRIMARY_BLOCKS = tuple(ALL_BLOCKS.keys())
LAMBDAS = (300.0, 1000.0, 3000.0, 10000.0, 30000.0)
BETAS = (0.5, 1.0, 2.0)
DEF_ALPHA, DEF_BETA, CLIP = 3000.0, 1.0, 1e-6


def select_lambda_beta(manual, tr, va, resid, final, labels, task, metric, seed):
    """Grid-search the ridge corrector (lambda, beta) on the validation metric.

    Same symmetric tuning move granted to the tuned-concat baseline, so GRiC's
    "fixed default" can be shown to be a fair (not lucky) choice. Returns the
    full-array validation-best prediction and the chosen (lambda, beta).
    """
    best = None  # (val_aligned, pred_full, lam, beta)
    for lam in LAMBDAS:
        corr = ridge_corrector(manual, tr, resid, lam, seed + 101)[1]
        for beta in BETAS:
            pred = apply_additive(final, corr, beta, task)
            v = aligned(score_metric(labels[va], pred[va], metric), metric)
            if best is None or v > best[0]:
                best = (v, pred, lam, beta)
    return best[1], best[2], best[3]


def run_valtuned(dataset: str, seed: int, cache_version: str = "gcn", blocks=PRIMARY_BLOCKS,
                 *, residual_source="is") -> list[dict]:
    split = load_split(dataset, seed)
    labels = load_labels(dataset, split)
    metric, task = metric_and_task(dataset)
    tr = split["split"].to_numpy() == "train"
    va = split["split"].to_numpy() == "valid"
    te = split["split"].to_numpy() == "test"
    _, oof, final = load_gnn_cache(cache_version, dataset, seed, split,
                                   require_oof=residual_source == "oof", fit_on="train")
    fit_scores = fitting_scores(residual_source, final, oof)
    if task == "classification":
        fit_scores = np.clip(fit_scores, CLIP, 1.0 - CLIP)
        final = np.clip(final, CLIP, 1.0 - CLIP)

    rows: list[dict] = []
    for block in blocks:
        manual = preprocess_manual(load_features(block, dataset, split)[0], tr)
        y_tr = labels[tr].astype(np.float64)
        resid = residual_target(y_tr, fit_scores[tr])

        fixed_pred = apply_additive(
            final, ridge_corrector(manual, tr, resid, DEF_ALPHA, seed + 101)[1], DEF_BETA, task
        )
        tuned_pred, lam, beta = select_lambda_beta(manual, tr, va, resid, final, labels, task, metric, seed)

        rows.append({"dataset": dataset, "seed": seed, "block": block, "variant": "recap_fixed",
                     "residual_source": residual_source, "split": "test", "metric": metric, "task": task,
                     "value": float(score_metric(labels[te], fixed_pred[te], metric)),
                     "lambda": DEF_ALPHA, "beta": DEF_BETA})
        rows.append({"dataset": dataset, "seed": seed, "block": block, "variant": "recap_valtuned",
                     "residual_source": residual_source, "split": "test", "metric": metric, "task": task,
                     "value": float(score_metric(labels[te], tuned_pred[te], metric)),
                     "lambda": lam, "beta": beta})
    return rows
