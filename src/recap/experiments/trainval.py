"""TDC-style train+valid refit protocol vs train-only, on a fixed GNN.

Question: does giving every method the leaderboard-standard budget (select
hyperparameters on validation, then refit the final model on train+valid) change
GRiC's regression weakness? Each method is scored under BOTH protocols on the same
fixed test, so the per-endpoint recovery is a direct subtraction.

Protocol (documented; the deviation is intentional and symmetric across methods):
  - selection : train-only `gcn` cache + the official valid split -> pick the
                hyperparameter (alpha/C for concat/manual, lambda/beta for GRiC).
  - refit     : `gcn_tv` cache (GNN retrained on train+valid) -> refit the readout on
                train+valid with the selected hyperparameter, predict test once.
  - the minor inconsistency (selection embedding != refit embedding) is inherent to
    "select then add data" and is applied identically to every method.

Emits one row per (variant, protocol, test). protocol in {train, trainval}.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recap.baselines.readouts import make_label_estimator, predict_label, stacking_input, tuned_linear_full
from recap.correction.residual import apply_additive, fitting_scores, residual_target, ridge_corrector
from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task
from recap.eval.metrics import aligned, score_all, score_metric
from recap.experiments.valtuned import select_lambda_beta
from recap.preprocess.manual import preprocess_encoder, preprocess_manual

DEFAULT_ALPHA, DEFAULT_BETA, CLIP = 3000.0, 1.0, 1e-6

TIER = {
    "gnn_only": "reference", "manual_only": "reference",
    "concat_tuned": "main", "recap": "main", "recap_valtuned": "main",
    "avg": "tier2", "weighted_ensemble": "tier2", "stacking_tuned": "tier2",
}


def _refit_linear(x, labels, fit_mask, task, param):
    """Refit a linear readout with a FIXED (already selected) reg strength on fit_mask."""
    kw = {"alpha": param} if task == "regression" else {"C": param}
    model = make_label_estimator(task, **kw).fit(x[fit_mask], labels[fit_mask])
    return predict_label(model, x, task)


def _clip(p, task):
    return np.clip(p, CLIP, 1 - CLIP) if task == "classification" else p


def _blend(a, b, w, task):
    out = w * np.asarray(a, np.float64) + (1 - w) * np.asarray(b, np.float64)
    return _clip(out.astype(np.float32), task)


@dataclass
class TrainvalPreds:
    """Per-(dataset, seed) trainval-protocol outputs plus the refit-side context the
    mechanism controls (target_centered/self_h/permuted) are built from. `preds` maps
    (variant, protocol) -> full prediction vector, exactly as scored by run_trainval_one;
    the train+valid refit context (fin_t, m_tv, hp_t, resid_t) lets a downstream module
    add residual-target controls under the identical protocol without re-selecting."""
    dataset: str
    seed: int
    labels: np.ndarray
    te: np.ndarray
    trval: np.ndarray
    task: str
    metric: str
    preds: dict
    fin_t: np.ndarray   # GNN final prediction, train+valid refit (clipped for clf)
    m_tv: np.ndarray    # manual features, standardized on train+valid
    hp_t: np.ndarray    # encoder embedding, standardized on train+valid
    resid_t: np.ndarray  # selected IS or OOF residual target on train+valid
    y: np.ndarray       # labels as float64


def build_trainval_preds(dataset, seed, sel_cache="gcn", tv_cache="gcn_tv", block="all", *, residual_source="is") -> TrainvalPreds:
    """Reproduce the trainval refit protocol and return every variant's prediction
    vector (no scoring). Single source of truth shared by run_trainval_one (scoring)
    and the mechanism analysis (per-molecule decomposition + residual-target controls)."""
    split = load_split(dataset, seed)
    labels = load_labels(dataset, split)
    metric, task = metric_and_task(dataset)
    tr = split["split"].to_numpy() == "train"
    va = split["split"].to_numpy() == "valid"
    te = split["split"].to_numpy() == "test"
    trval = tr | va
    y = labels.astype(np.float64)

    raw_manual = load_features(block, dataset, split)[0]
    m_sel = preprocess_manual(raw_manual, tr)       # selection: standardize on train
    m_tv = preprocess_manual(raw_manual, trval)     # refit: standardize on train+valid

    h_s, oof_s, fin_s = load_gnn_cache(sel_cache, dataset, seed, split, fit_on="train")   # train-only GNN
    h_t, oof_t, fin_t = load_gnn_cache(tv_cache, dataset, seed, split, fit_on="trainval")    # train+valid GNN
    if task == "classification":
        oof_s, fin_s = np.clip(oof_s, CLIP, 1 - CLIP), np.clip(fin_s, CLIP, 1 - CLIP)
        oof_t, fin_t = np.clip(oof_t, CLIP, 1 - CLIP), np.clip(fin_t, CLIP, 1 - CLIP)
    hp_s = preprocess_encoder(h_s, tr)
    hp_t = preprocess_encoder(h_t, trval)
    resid_s = residual_target(y[tr], fitting_scores(residual_source, fin_s, oof_s)[tr])
    resid_t = residual_target(y[trval], fitting_scores(residual_source, fin_t, oof_t)[trval])

    # --- selection (train-only gcn + valid) ---
    man_train, alpha_man = tuned_linear_full(m_sel, labels, tr, va, task, metric, seed)
    con_train, alpha_con = tuned_linear_full(np.concatenate([hp_s, m_sel], 1), labels, tr, va, task, metric, seed)
    _o, corr_s = ridge_corrector(m_sel, tr, resid_s, DEFAULT_ALPHA, seed + 101)
    recap_train = apply_additive(fin_s, corr_s, DEFAULT_BETA, task)
    rv_train, lam_v, beta_v = select_lambda_beta(m_sel, tr, va, resid_s, fin_s, labels, task, metric, seed)

    # ensemble family (tier 2): select the mixing weight / meta-strength on valid (train-only)
    w_star, w_obj = 0.5, -np.inf
    for w in np.linspace(0.0, 1.0, 21):
        obj = aligned(score_metric(labels[va], _blend(fin_s, man_train, w, task)[va], metric), metric)
        if obj > w_obj:
            w_obj, w_star = obj, w
    stack_train, alpha_stk = tuned_linear_full(stacking_input(m_sel, oof_s, fin_s, tr), labels, tr, va, task, metric, seed)

    # --- refit on train+valid (gcn_tv) with the selected hyperparameters ---
    man_tv = _refit_linear(m_tv, labels, trval, task, alpha_man)
    con_tv = _refit_linear(np.concatenate([hp_t, m_tv], 1), labels, trval, task, alpha_con)
    recap_tv = apply_additive(fin_t, ridge_corrector(m_tv, trval, resid_t, DEFAULT_ALPHA, seed + 101)[1], DEFAULT_BETA, task)
    rv_tv = apply_additive(fin_t, ridge_corrector(m_tv, trval, resid_t, lam_v, seed + 101)[1], beta_v, task)
    stack_tv = _refit_linear(stacking_input(m_tv, oof_t, fin_t, trval), labels, trval, task, alpha_stk)

    preds = {
        ("gnn_only", "train"): fin_s, ("gnn_only", "trainval"): fin_t,
        ("manual_only", "train"): _clip(man_train, task), ("manual_only", "trainval"): _clip(man_tv, task),
        ("concat_tuned", "train"): _clip(con_train, task), ("concat_tuned", "trainval"): _clip(con_tv, task),
        ("recap", "train"): recap_train, ("recap", "trainval"): recap_tv,
        ("recap_valtuned", "train"): rv_train, ("recap_valtuned", "trainval"): rv_tv,
        ("avg", "train"): _blend(fin_s, man_train, 0.5, task), ("avg", "trainval"): _blend(fin_t, man_tv, 0.5, task),
        ("weighted_ensemble", "train"): _blend(fin_s, man_train, w_star, task),
        ("weighted_ensemble", "trainval"): _blend(fin_t, man_tv, w_star, task),
        ("stacking_tuned", "train"): _clip(stack_train, task), ("stacking_tuned", "trainval"): _clip(stack_tv, task),
    }
    return TrainvalPreds(
        dataset=dataset, seed=seed, labels=labels, te=te, trval=trval, task=task, metric=metric,
        preds=preds, fin_t=fin_t, m_tv=m_tv, hp_t=hp_t, resid_t=resid_t, y=y,
    )


def run_trainval_one(dataset, seed, sel_cache="gcn", tv_cache="gcn_tv", block="all", *, residual_source="is") -> list[dict]:
    P = build_trainval_preds(dataset, seed, sel_cache, tv_cache, block, residual_source=residual_source)
    labels, te, task, metric = P.labels, P.te, P.task, P.metric
    rows: list[dict] = []
    for (variant, protocol), pred in P.preds.items():
        rows.append({
            "dataset": dataset, "seed": seed, "block": block, "variant": variant, "tier": TIER[variant],
            "residual_source": residual_source, "protocol": protocol, "split": "test", "metric": metric, "task": task,
            "value": float(score_metric(labels[te], pred[te], metric)),
            **score_all(labels[te], pred[te], task),
        })
    return rows
