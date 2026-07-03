"""score_all battery: keys, known values, and graceful degenerate handling."""

import numpy as np

from recap.eval.metrics import (
    CLASSIFICATION_BATTERY,
    REGRESSION_BATTERY,
    score_all,
    score_metric,
)


def test_regression_battery_keys_and_values():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.0, 2.0, 3.0, 4.0])  # perfect
    out = score_all(y, p, "regression")
    assert set(out) == set(REGRESSION_BATTERY)
    assert out["mae"] == 0.0
    assert out["rmse"] == 0.0
    assert abs(out["r2"] - 1.0) < 1e-9
    assert abs(out["pearson"] - 1.0) < 1e-9
    assert abs(out["spearman"] - 1.0) < 1e-9


def test_regression_rmse_matches_manual():
    y = np.array([0.0, 0.0, 0.0])
    p = np.array([1.0, 1.0, 1.0])
    out = score_all(y, p, "regression")
    assert abs(out["mae"] - 1.0) < 1e-9
    assert abs(out["rmse"] - 1.0) < 1e-9


def test_classification_battery_keys_and_perfect_scores():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    out = score_all(y, p, "classification")
    assert set(out) == set(CLASSIFICATION_BATTERY)
    assert abs(out["roc_auc"] - 1.0) < 1e-9
    assert abs(out["pr_auc"] - 1.0) < 1e-9
    assert abs(out["accuracy"] - 1.0) < 1e-9  # threshold 0.5 separates perfectly
    assert abs(out["mcc"] - 1.0) < 1e-9


def test_classification_threshold_metrics_use_half():
    # prob just above/below 0.5 flips the threshold-0.5 prediction
    y = np.array([0, 1, 0, 1])
    p = np.array([0.49, 0.51, 0.49, 0.51])
    out = score_all(y, p, "classification")
    assert abs(out["accuracy"] - 1.0) < 1e-9


def test_single_class_truth_yields_nan_not_crash():
    y = np.array([1, 1, 1, 1])  # roc-auc/pr-auc undefined
    p = np.array([0.2, 0.4, 0.6, 0.8])
    out = score_all(y, p, "classification")
    assert np.isnan(out["roc_auc"])
    assert np.isfinite(out["brier"])  # brier still defined


def test_score_metric_matches_battery_for_primary():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.3, 0.7, 0.9])
    assert abs(score_metric(y, p, "roc-auc") - score_all(y, p, "classification")["roc_auc"]) < 1e-9
    yr = np.array([1.0, 2.0, 3.0, 5.0])
    pr = np.array([1.1, 2.2, 2.9, 4.5])
    assert abs(score_metric(yr, pr, "mae") - score_all(yr, pr, "regression")["mae"]) < 1e-9
