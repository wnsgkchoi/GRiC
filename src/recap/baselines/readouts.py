"""Baseline readouts — all consume the same fixed GNN cache + manual block.

These are the comparators GRiC is measured against: the naive fixed-penalty
concat/stacking readouts, their validation-tuned counterparts, an MLP, and the
GNN-only / manual-only references. Building blocks (OOF label predictor, tuned
linear fit, MLP fit); the experiment runners assemble the actual input matrices.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor

from recap.eval.metrics import aligned, score_metric

# Wide validation grids so the tuned concat/stacking baselines are genuinely
# *each-optimal* (fairness): regression reaches the strong-ridge end (heavy-tail
# endpoints like caco2/vdss need it), classification reaches strong regularization
# (small C) for small-data endpoints. Matches the breadth of GRiC's own lambda grid.
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 30000.0)
LOGISTIC_CS = (1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0)


def make_label_estimator(task: str, alpha: float = 1.0, C: float = 1.0):
    if task == "regression":
        return Ridge(alpha=alpha)
    return LogisticRegression(C=C, max_iter=1000)


def predict_label(model, x: np.ndarray, task: str) -> np.ndarray:
    if task == "regression":
        return model.predict(x).astype(np.float32)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1].astype(np.float32)
    return expit(model.decision_function(x)).astype(np.float32)


def _splitter(y: np.ndarray, task: str, seed: int, n_splits: int = 3):
    if task == "classification" and np.min(np.bincount(y.astype(int))) >= n_splits:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def oof_and_full_label(x, labels, train_mask, task, seed, alpha=1.0, C=1.0, n_splits=3):
    """Cross-fitted OOF label predictions on train rows + full-fit prediction on all."""
    train_x, train_y = x[train_mask], labels[train_mask]
    oof = np.zeros(labels.shape[0], dtype=np.float32)
    idx = np.flatnonzero(train_mask)
    for fit_idx, hold_idx in _splitter(train_y, task, seed, n_splits).split(train_x, train_y):
        model = make_label_estimator(task, alpha, C).fit(train_x[fit_idx], train_y[fit_idx])
        oof[idx[hold_idx]] = predict_label(model, train_x[hold_idx], task)
    model = make_label_estimator(task, alpha, C).fit(train_x, train_y)
    return oof, predict_label(model, x, task)


def tuned_linear_full(x, labels, train_mask, valid_mask, task, metric, seed):
    """Linear readout with regularization strength selected on the validation metric."""
    train_x, train_y = x[train_mask], labels[train_mask]
    valid_x, valid_y = x[valid_mask], labels[valid_mask]
    grid = RIDGE_ALPHAS if task == "regression" else LOGISTIC_CS
    if task == "classification" and np.unique(train_y.astype(int)).shape[0] < 2:
        return np.full(x.shape[0], float(train_y.mean()), dtype=np.float32), float("nan")
    best_param, best_obj = grid[0], -np.inf
    for param in grid:
        kw = {"alpha": param} if task == "regression" else {"C": param}
        model = make_label_estimator(task, **kw).fit(train_x, train_y)
        obj = aligned(score_metric(valid_y, predict_label(model, valid_x, task), metric), metric)
        if obj > best_obj:
            best_obj, best_param = obj, param
    kw = {"alpha": best_param} if task == "regression" else {"C": best_param}
    model = make_label_estimator(task, **kw).fit(train_x, train_y)
    return predict_label(model, x, task), float(best_param)


def mlp_full(x, labels, train_mask, task, seed, hidden=(256, 128), max_iter=500):
    train_x, train_y = x[train_mask], labels[train_mask]
    if task == "regression":
        model = MLPRegressor(hidden_layer_sizes=hidden, max_iter=max_iter, random_state=seed)
        return model.fit(train_x, train_y).predict(x).astype(np.float32)
    model = MLPClassifier(hidden_layer_sizes=hidden, max_iter=max_iter, random_state=seed)
    return model.fit(train_x, train_y.astype(int)).predict_proba(x)[:, 1].astype(np.float32)


def stacking_input(manual: np.ndarray, gnn_oof_pred, gnn_final_pred, train_mask) -> np.ndarray:
    """Stacking meta-learner input: [manual ; GNN prediction], with the GNN column
    using OOF predictions on train rows and the final prediction elsewhere."""
    gnn_col = np.where(train_mask, gnn_oof_pred, gnn_final_pred).astype(np.float32)
    return np.concatenate([manual, gnn_col[:, None]], axis=1)
