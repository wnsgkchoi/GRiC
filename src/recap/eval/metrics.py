"""TDC-style metric helpers and direction alignment.

`score_metric` returns the single TDC-primary metric used everywhere for model
selection and the paper headline. `score_all` adds the full diagnostic battery
(reported, never selected on) plus calibration, so reviewers cannot claim the
metric was cherry-picked. The TDC-primary stays the only selection/headline axis.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from recap.eval.calibration import brier_score, ece, nll

REGRESSION_METRICS = {"mae", "spearman"}
CLASSIFICATION_METRICS = {"roc-auc", "pr-auc"}
LOWER_IS_BETTER = {"mae"}

# Full diagnostic batteries, reported per prediction. NEVER used for model
# selection or the headline — that stays the TDC-primary metric (score_metric).
REGRESSION_BATTERY = ("mae", "rmse", "r2", "pearson", "spearman")
CLASSIFICATION_BATTERY = (
    "roc_auc", "pr_auc", "accuracy", "f1", "mcc", "balanced_acc", "brier", "ece", "nll"
)


def task_from_metric(metric: str) -> str:
    if metric in REGRESSION_METRICS:
        return "regression"
    if metric in CLASSIFICATION_METRICS:
        return "classification"
    raise ValueError(f"Unsupported metric: {metric}")


def score_metric(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    if metric == "mae":
        return float(mean_absolute_error(y_true, y_pred))
    if metric == "spearman":
        value = spearmanr(y_true, y_pred).statistic
        return float(value) if np.isfinite(value) else float("nan")
    if metric == "roc-auc":
        return float(roc_auc_score(y_true, y_pred))
    if metric == "pr-auc":
        return float(average_precision_score(y_true, y_pred))
    raise ValueError(f"Unsupported metric: {metric}")


def aligned(value: float, metric: str) -> float:
    """Direction-align so that larger is always better (negate MAE)."""
    return -value if metric in LOWER_IS_BETTER else value


def _safe(fn) -> float:
    """Evaluate a metric, returning NaN on degenerate input (e.g. single class,
    constant prediction) so one bad metric never drops the whole result row."""
    try:
        v = float(fn())
        return v if np.isfinite(v) else float("nan")
    except Exception:  # noqa: BLE001 — diagnostic battery: tolerate per-metric failure
        return float("nan")


def score_all(y_true: np.ndarray, y_pred: np.ndarray, task: str) -> dict[str, float]:
    """Full diagnostic metric battery for one prediction (reported, not selected on).

    Regression: mae, rmse, r2, pearson, spearman.
    Classification: roc_auc, pr_auc + threshold-0.5 accuracy/f1/mcc/balanced_acc
    (threshold metrics are coarse diagnostics — never use them to select a model
    or as the headline) + calibration (brier, ece, nll).
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if task == "regression":
        return {
            "mae": _safe(lambda: mean_absolute_error(y, p)),
            "rmse": _safe(lambda: np.sqrt(mean_squared_error(y, p))),
            "r2": _safe(lambda: r2_score(y, p)),
            "pearson": _safe(lambda: pearsonr(y, p).statistic),
            "spearman": _safe(lambda: spearmanr(y, p).statistic),
        }
    if task == "classification":
        yhat = (p >= 0.5).astype(int)
        yint = y.astype(int)
        return {
            "roc_auc": _safe(lambda: roc_auc_score(yint, p)),
            "pr_auc": _safe(lambda: average_precision_score(yint, p)),
            "accuracy": _safe(lambda: accuracy_score(yint, yhat)),
            "f1": _safe(lambda: f1_score(yint, yhat, zero_division=0)),
            "mcc": _safe(lambda: matthews_corrcoef(yint, yhat)),
            "balanced_acc": _safe(lambda: balanced_accuracy_score(yint, yhat)),
            "brier": _safe(lambda: brier_score(yint, p)),
            "ece": _safe(lambda: ece(yint, p)),
            "nll": _safe(lambda: nll(yint, p)),
        }
    raise ValueError(f"Unsupported task: {task}")
