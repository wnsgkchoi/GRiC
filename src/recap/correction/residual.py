"""Residual-correction primitives.

GRiC fits a ridge corrector to in-sample errors from a frozen predictor. The
experimental helpers below also supply cross-fitted predictions for baselines
and residual-source controls.

Design choices are deliberately decoupled so the mechanism grid can vary one axis
at a time:
  - corrector family / strength : pls_corrector(C) | ridge_corrector(alpha)
  - target                      : residual_target | centered_target
  - application form            : apply_additive (coeff fixed to 1) | apply_learned_coef
"""

from __future__ import annotations

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold

CLIP_EPS = 1e-6


# --- targets ----------------------------------------------------------------
def residual_target(y_train: np.ndarray, base_oof_train: np.ndarray) -> np.ndarray:
    """Signed error between fitting labels and the supplied GNN scores (IS or OOF)."""
    return y_train.astype(np.float64) - base_oof_train.astype(np.float64)


def fitting_scores(residual_source, frozen_scores, oof_scores):
    """Select the scores subtracted from fitting labels."""
    if residual_source == "is":
        return frozen_scores
    if residual_source == "oof" and oof_scores is not None:
        return oof_scores
    raise ValueError("residual_source must be 'is', or 'oof' with cached fold scores")


def centered_target(y_train: np.ndarray) -> np.ndarray:
    """Centered label y - mean(y) (the target-centered control)."""
    y = y_train.astype(np.float64)
    return y - float(y.mean())


# --- correctors (cross-fitted OOF on train + full-fit prediction) -----------
def _oof_and_full(x, train_mask, target_train, make_estimator, seed, n_splits=3):
    train_x = x[train_mask]
    target = np.asarray(target_train, dtype=np.float64)
    oof = np.zeros(x.shape[0], dtype=np.float32)
    idx = np.flatnonzero(train_mask)
    for fit_idx, hold_idx in KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(train_x, target):
        model = make_estimator(fit_idx.shape[0])
        model.fit(train_x[fit_idx], target[fit_idx])
        oof[idx[hold_idx]] = np.asarray(model.predict(train_x[hold_idx])).reshape(-1)
    model = make_estimator(train_x.shape[0])
    model.fit(train_x, target)
    full = np.asarray(model.predict(x)).reshape(-1).astype(np.float32)
    return oof, full


def pls_corrector(x, train_mask, target_train, n_components, seed, n_splits=3):
    """Low-rank PLS corrector; n_components capped to feasible rank (full => OLS)."""
    n_train = int(train_mask.sum())
    cap = max(1, min(n_components, x.shape[1], n_train - 1))

    def make(fit_n: int):
        return PLSRegression(n_components=max(1, min(cap, fit_n - 1)), scale=False)

    return _oof_and_full(x, train_mask, target_train, make, seed, n_splits)


def ridge_corrector(x, train_mask, target_train, alpha, seed, n_splits=3):
    """Full-rank ridge corrector (L2 strength alpha)."""

    def make(_fit_n: int):
        return Ridge(alpha=alpha)

    return _oof_and_full(x, train_mask, target_train, make, seed, n_splits)


def lasso_corrector(x, train_mask, target_train, alpha, seed, n_splits=3):
    """L1 (Lasso) corrector (sparse, robust to MAE-style targets)."""
    from sklearn.linear_model import Lasso

    def make(_fit_n: int):
        return Lasso(alpha=alpha, max_iter=5000)

    return _oof_and_full(x, train_mask, target_train, make, seed, n_splits)


def huber_corrector(x, train_mask, target_train, alpha, seed, n_splits=3):
    """Robust Huber corrector (down-weights heavy-tailed residual outliers)."""
    from sklearn.linear_model import HuberRegressor

    def make(_fit_n: int):
        return HuberRegressor(alpha=alpha, max_iter=2000)

    return _oof_and_full(x, train_mask, target_train, make, seed, n_splits)


def mlp_corrector(x, train_mask, target_train, seed, n_splits=3):
    """Two-hidden-layer MLP corrector (capacity-matched nonlinear control)."""
    from sklearn.neural_network import MLPRegressor

    def make(_fit_n: int):
        return MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=300,
                            random_state=seed, early_stopping=True)

    return _oof_and_full(x, train_mask, target_train, make, seed, n_splits)


# --- application forms ------------------------------------------------------
def apply_additive(base_pred, correction, beta, task):
    """Fixed-base additive correction: base + beta * correction (coeff on base = 1).

    For classification the correction is added in probability space and clipped."""
    base = base_pred.astype(np.float64)
    corr = correction.astype(np.float64)
    if task == "regression":
        return (base + beta * corr).astype(np.float32)
    return np.clip(base + beta * corr, CLIP_EPS, 1.0 - CLIP_EPS).astype(np.float32)


def apply_learned_coef(base_oof, corr_oof, base_full, corr_full, y_train, train_mask, task):
    """Boundary control: learn (a, b) in a*base + b*correction instead of fixing a=1.

    Freeing the base coefficient turns the additive correction into a stacking-style
    combination; (a,b) are fit on out-of-fold features for honesty."""
    feat_train = np.column_stack(
        [base_oof[train_mask].astype(np.float64), corr_oof[train_mask].astype(np.float64)]
    )
    combiner = LinearRegression().fit(feat_train, y_train.astype(np.float64))
    pred = combiner.predict(
        np.column_stack([base_full.astype(np.float64), corr_full.astype(np.float64)])
    ).astype(np.float32)
    if task == "classification":
        pred = np.clip(pred, CLIP_EPS, 1.0 - CLIP_EPS).astype(np.float32)
    return pred


def apply_logit(base_pred, correction, beta):
    """Logit-space additive correction (classification): sigmoid(logit(p) + beta*corr).

    The sigmoid keeps outputs in (0,1), so NO clipping is ever needed — this is the
    clip-free alternative to the probability-space rule, at some discrimination cost."""
    from scipy.special import expit, logit

    base = np.clip(base_pred.astype(np.float64), CLIP_EPS, 1.0 - CLIP_EPS)
    return expit(logit(base) + beta * correction.astype(np.float64)).astype(np.float32)
