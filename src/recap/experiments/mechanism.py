"""Mechanism analysis on the trainval (headline) protocol.

Built on `build_trainval_preds`, so every prediction here is on the SAME fixed-GCN,
train+valid-refit path that produces Tables 1-4 -- there is no protocol mismatch to
explain away. Two analyses:

(1) Residual-target controls. GRiC fits its corrector to the OOF residual r = y - f(G).
    We refit the corrector, under the identical apply_additive(f, .., beta=1) form, to
    three altered targets to isolate *why* the residual target works:
      - target_centered : y - mean(y) instead of the residual (tests "the residual, not
                          the raw label" -- i.e. that we correct the GNN's error rather
                          than re-predicting y and double-counting).
      - self_h          : the residual, but from the GNN's OWN embedding h instead of the
                          manual features m (tests "manual features carry complementary
                          signal" the encoder's linear readout cannot).
      - permuted        : the residual shuffled across molecules (tests that the gain comes
                          from per-molecule alignment, not a distributional shift).

(2) Per-molecule rescue/retain decomposition vs the first-order combiners. On the
    DISAGREEMENT cells of (GNN-only, manual-only) base correctness we ask how often each
    combiner beats the WORSE of the two base models:
      rescue = P(combiner beats the worse base | GNN wrong, manual right)
      retain = P(combiner beats the worse base | GNN right, manual wrong)
    classification "correct" = right side of 0.5; regression "better" = smaller |error|.
    An oracle selector scores 1.0 in both cells; equal-weight averaging ~0.5. GRiC's
    additive correction is not a selector, so high+balanced rescue/retain is evidence the
    correction is targeted (helps where the GNN errs without breaking where it is right).
"""

from __future__ import annotations

import zlib

import numpy as np

from recap.correction.residual import apply_additive, centered_target, ridge_corrector
from recap.eval.metrics import score_metric
from recap.experiments.trainval import DEFAULT_ALPHA, DEFAULT_BETA, build_trainval_preds

CONTROL_VARIANTS = ("target_centered", "self_h", "permuted")
DECOMP_VARIANTS = ("recap", "concat_tuned", "avg", "weighted_ensemble", "stacking_tuned")


def _perm_seed(dataset: str, seed: int) -> int:
    """Deterministic permutation seed (crc32, not hash(): hash() is salted per process)."""
    return int(zlib.crc32(f"{dataset}|{seed}".encode()))


def control_preds(P) -> dict[str, np.ndarray]:
    """The three residual-target controls as full prediction vectors (trainval refit)."""
    s = P.seed
    rng = np.random.default_rng(_perm_seed(P.dataset, s))
    return {
        "target_centered": apply_additive(
            P.fin_t, ridge_corrector(P.m_tv, P.trval, centered_target(P.y[P.trval]), DEFAULT_ALPHA, s + 101)[1],
            DEFAULT_BETA, P.task),
        "self_h": apply_additive(
            P.fin_t, ridge_corrector(P.hp_t, P.trval, P.resid_t, DEFAULT_ALPHA, s + 101)[1],
            DEFAULT_BETA, P.task),
        "permuted": apply_additive(
            P.fin_t, ridge_corrector(P.m_tv, P.trval, rng.permutation(P.resid_t), DEFAULT_ALPHA, s + 101)[1],
            DEFAULT_BETA, P.task),
    }


def control_row(P) -> dict:
    """GRiC and the three residual-target controls on the test primary metric."""
    te, y, metric = P.te, P.labels, P.metric
    row = {"dataset": P.dataset, "seed": P.seed, "metric": metric, "task": P.task,
           "recap": float(score_metric(y[te], P.preds[("recap", "trainval")][te], metric))}
    for name, pred in control_preds(P).items():
        row[name] = float(score_metric(y[te], pred[te], metric))
    return row


def decomp_rows(P) -> list[dict]:
    """Per-variant rescue/retain hit counts on the (gnn, manual) base-correctness
    disagreement cells. A "hit" = the combiner ends up siding with the base that was
    right: for classification, on the correct side of 0.5; for regression, nearer the
    base that is closer to the true value than the base that is further (so equal-weight
    averaging, which lands on the midpoint, is non-selective by construction). An oracle
    selector hits in every cell; the rates separate selective combiners from blends."""
    te, task = P.te, P.task
    yt = P.labels[te]
    g = P.preds[("gnn_only", "trainval")][te]
    m = P.preds[("manual_only", "trainval")][te]
    if task == "classification":
        g_ok = ((g >= 0.5).astype(int) == yt.astype(int))
        m_ok = ((m >= 0.5).astype(int) == yt.astype(int))

        def hit(v):
            return (v >= 0.5).astype(int) == yt.astype(int)
    else:  # the base closer to y is "right"; ties go to the GNN
        eg, em = np.abs(g - yt), np.abs(m - yt)
        g_ok, m_ok = eg <= em, em < eg
        better = np.where(g_ok, g, m)
        worse = np.where(g_ok, m, g)

        def hit(v):
            return np.abs(v - better) < np.abs(v - worse)

    rescue_cell = (~g_ok) & m_ok    # GNN wrong/further, manual right/closer
    retain_cell = g_ok & (~m_ok)    # GNN right/closer, manual wrong/further
    rows = []
    for v in DECOMP_VARIANTS:
        w = hit(P.preds[(v, "trainval")][te])
        rows.append({
            "dataset": P.dataset, "seed": P.seed, "task": task, "variant": v,
            "rescue_n": int(rescue_cell.sum()), "rescue_hits": int(w[rescue_cell].sum()),
            "retain_n": int(retain_cell.sum()), "retain_hits": int(w[retain_cell].sum()),
        })
    return rows


def mechanism_one(dataset: str, seed: int):
    """Returns (control_row, decomp_rows) for one (dataset, seed) under the trainval protocol."""
    P = build_trainval_preds(dataset, seed, residual_source="oof")
    return control_row(P), decomp_rows(P)
