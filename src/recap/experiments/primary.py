"""Primary experiment: GNN+manual fusion lineage (main) + ensemble family (Tier 2)
+ mechanism ablations, all on the SAME fixed GNN cache.

Per (dataset, seed, block) it scores, on a fixed GCN embedding + manual block:

  reference : gnn_only, manual_only
  main      : concat_tuned (the fair linear fusion), recap (fixed lambda=3000),
              recap_valtuned (per-endpoint validation-tuned lambda,beta)
              [fusion-style reconstructions — Add-GNN/FH-GNN/MLFGNN — live in fusion.py]
  tier2     : avg (0.5), weighted_ensemble (validation-alpha), stacking_tuned
              [learned-gate ensemble lives in fusion.py, it needs a torch gate]
  ablation  : concat_fixed/reg, stacking_fixed/reg, mlp_concat, self_h,
              target_centered, permuted, recap_learnedcoef (un-fix base coeff)

Each prediction gets the FULL metric battery (score_all) plus per-method fit_seconds.
The TDC-primary metric stays in `value`/`metric` for model selection and the headline;
secondary metrics are reported, never selected on (fairness).

GRiC fixes the GNN coefficient to 1 (apply_additive). recap_learnedcoef frees that
coefficient (apply_learned_coef) purely as an ablation — un-fixing collapses GRiC into
a stacking-style combination and is never promoted to a method.
"""

from __future__ import annotations

import time

import numpy as np

from recap.baselines.readouts import mlp_full, oof_and_full_label, stacking_input, tuned_linear_full
from recap.correction import GRiC
from recap.correction.residual import (
    apply_additive,
    apply_learned_coef,
    centered_target,
    fitting_scores,
    residual_target,
    ridge_corrector,
)
from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task
from recap.eval.metrics import aligned, score_all, score_metric
from recap.experiments.valtuned import select_lambda_beta
from recap.features.blocks import BLOCKS as ALL_BLOCKS
from recap.preprocess.manual import preprocess_encoder, preprocess_manual

PRIMARY_BLOCKS = tuple(ALL_BLOCKS.keys())
DEFAULT_ALPHA = 3000.0  # ridge corrector strength, validation-selected (E0; 22-ds peak)
DEFAULT_BETA = 1.0
CLIP = 1e-6

TIER = {
    "gnn_only": "reference", "manual_only": "reference",
    "concat_tuned": "main", "recap": "main", "recap_valtuned": "main",
    "avg": "tier2", "weighted_ensemble": "tier2", "stacking_tuned": "tier2",
    "concat_fixed": "ablation", "concat_reg": "ablation",
    "stacking_fixed": "ablation", "stacking_reg": "ablation", "mlp_concat": "ablation",
    "self_h": "ablation", "target_centered": "ablation", "permuted": "ablation",
    "recap_learnedcoef": "ablation",
}


def _timed(fn):
    """Run a prediction-producing thunk, returning (prediction, fit_seconds)."""
    t = time.perf_counter()
    pred = fn()
    return pred, float(time.perf_counter() - t)


def _blend(a, b, w, task):
    out = w * a.astype(np.float64) + (1.0 - w) * b.astype(np.float64)
    return np.clip(out, CLIP, 1.0 - CLIP).astype(np.float32) if task == "classification" else out.astype(np.float32)


def _best_alpha(gnn_final, manual_full, labels, va, metric, task):
    best_w, best_obj = 0.5, -np.inf
    for w in np.linspace(0.0, 1.0, 21):
        pred = _blend(gnn_final, manual_full, w, task)
        obj = aligned(score_metric(labels[va], pred[va], metric), metric)
        if obj > best_obj:
            best_obj, best_w = obj, w
    return best_w


def score_gric(dataset, seed, cache_version="gcn_tv", *, residual_source="is", fit_on="trainval", block="all"):
    """Score the primary fixed-penalty GRiC recipe on the official held-out test split."""
    split = load_split(dataset, seed)
    labels = load_labels(dataset, split).astype(np.float64)
    metric, task = metric_and_task(dataset)
    _, oof, frozen = load_gnn_cache(cache_version, dataset, seed, split,
                                    require_oof=residual_source == "oof", fit_on=fit_on)
    fit = split["split"].isin(("train", "valid") if fit_on == "trainval" else ("train",)).to_numpy()
    test = split["split"].eq("test").to_numpy()
    scores = fitting_scores(residual_source, frozen, oof)
    features = load_features(block, dataset, split)[0]
    model = GRiC(task).fit(features[fit], labels[fit], scores[fit])
    prediction = model.predict(features[test], frozen[test])
    return {
        "dataset": dataset, "seed": seed, "variant": "recap", "block": block,
        "residual_source": residual_source, "protocol": fit_on, "split": "test", "n_fit": int(fit.sum()),
        "metric": metric, "task": task, "value": score_metric(labels[test], prediction, metric),
        **score_all(labels[test], prediction, task),
    }


def run_one(dataset: str, seed: int, cache_version: str = "gcn", blocks=PRIMARY_BLOCKS,
            *, residual_source="is") -> list[dict]:
    """Run the train-only comparison battery, including OOF stacking controls."""
    split = load_split(dataset, seed)
    labels = load_labels(dataset, split)
    metric, task = metric_and_task(dataset)
    tr = split["split"].to_numpy() == "train"
    va = split["split"].to_numpy() == "valid"
    te = split["split"].to_numpy() == "test"

    h, gnn_oof, gnn_final = load_gnn_cache(cache_version, dataset, seed, split, fit_on="train")
    if task == "classification":
        gnn_oof = np.clip(gnn_oof, CLIP, 1.0 - CLIP)
        gnn_final = np.clip(gnn_final, CLIP, 1.0 - CLIP)
    h_pre = preprocess_encoder(h, tr)

    rows: list[dict] = []
    for block in blocks:
        manual = preprocess_manual(load_features(block, dataset, split)[0], tr)
        y_tr = labels[tr].astype(np.float64)
        resid = residual_target(y_tr, fitting_scores(residual_source, gnn_final, gnn_oof)[tr])

        # predictions, each with its own fit time. (variant -> (pred_full, fit_seconds))
        preds: dict[str, tuple[np.ndarray, float]] = {}
        preds["gnn_only"] = (gnn_final, 0.0)  # backbone cost is in the cache's train_seconds
        # manual_only is validation-tuned on the same wide grid as concat — a fair
        # each-optimal reference ("does fusion even beat the best manual readout?").
        manual_full, m_dt = _timed(lambda: tuned_linear_full(manual, labels, tr, va, task, metric, seed)[0])
        preds["manual_only"] = (manual_full, m_dt)

        concat = np.concatenate([h_pre, manual], axis=1)
        preds["concat_fixed"] = _timed(lambda: oof_and_full_label(concat, labels, tr, task, seed)[1])
        preds["concat_reg"] = _timed(
            lambda: oof_and_full_label(concat, labels, tr, task, seed, alpha=1000.0, C=0.01)[1]
        )
        preds["concat_tuned"] = _timed(
            lambda: tuned_linear_full(concat, labels, tr, va, task, metric, seed)[0]
        )

        stack_x = stacking_input(manual, gnn_oof, gnn_final, tr)
        preds["stacking_fixed"] = _timed(lambda: oof_and_full_label(stack_x, labels, tr, task, seed)[1])
        preds["stacking_reg"] = _timed(
            lambda: oof_and_full_label(stack_x, labels, tr, task, seed, alpha=1000.0, C=0.01)[1]
        )
        preds["stacking_tuned"] = _timed(
            lambda: tuned_linear_full(stack_x, labels, tr, va, task, metric, seed)[0]
        )
        preds["mlp_concat"] = _timed(lambda: mlp_full(concat, labels, tr, task, seed))

        # tier 2: closed-form / cheap ensembles (learned-gate ensemble is in fusion.py)
        preds["avg"] = _timed(lambda: _blend(gnn_final, manual_full, 0.5, task))
        preds["weighted_ensemble"] = _timed(
            lambda: _blend(gnn_final, manual_full, _best_alpha(gnn_final, manual_full, labels, va, metric, task), task)
        )

        # GRiC (GNN coefficient fixed to 1). The default corrector is fit once and
        # shared with the learned-coefficient ablation below (marginal cost only).
        (co_oof, co_full), corr_dt = _timed(
            lambda: ridge_corrector(manual, tr, resid, DEFAULT_ALPHA, seed + 101)
        )
        preds["recap"] = (apply_additive(gnn_final, co_full, DEFAULT_BETA, task), corr_dt)
        preds["recap_valtuned"] = _timed(
            lambda: select_lambda_beta(manual, tr, va, resid, gnn_final, labels, task, metric, seed)[0]
        )

        # ablations
        preds["recap_learnedcoef"] = (
            apply_learned_coef(gnn_oof, co_oof, gnn_final, co_full, y_tr, tr, task), corr_dt
        )
        preds["target_centered"] = _timed(
            lambda: apply_additive(
                gnn_final, ridge_corrector(manual, tr, centered_target(y_tr), DEFAULT_ALPHA, seed + 101)[1],
                DEFAULT_BETA, task,
            )
        )
        preds["self_h"] = _timed(
            lambda: apply_additive(
                gnn_final, ridge_corrector(h_pre, tr, resid, DEFAULT_ALPHA, seed + 101)[1], DEFAULT_BETA, task
            )
        )
        rng = np.random.default_rng(abs(hash((dataset, block, seed))) % (2**32))
        perm = rng.permutation(resid)
        preds["permuted"] = _timed(
            lambda: apply_additive(
                gnn_final, ridge_corrector(manual, tr, perm, DEFAULT_ALPHA, seed + 101)[1], DEFAULT_BETA, task
            )
        )

        for name, (pred, fit_seconds) in preds.items():
            for split_name, mask in (("valid", va), ("test", te)):
                battery = score_all(labels[mask], pred[mask], task)
                rows.append({
                    "dataset": dataset, "seed": seed, "block": block, "variant": name,
                    "residual_source": residual_source, "tier": TIER[name], "split": split_name, "metric": metric, "task": task,
                    "value": float(score_metric(labels[mask], pred[mask], metric)),
                    "fit_seconds": fit_seconds, **battery,
                })
    return rows
