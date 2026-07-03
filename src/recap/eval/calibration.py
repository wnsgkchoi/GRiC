"""Calibration metrics for binary-classification probabilities."""

from __future__ import annotations

import numpy as np


def brier_score(y_true: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def ece(y_true: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error, 15 equal-width bins, mean absolute gap."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    n = len(p)
    error = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        error += (count / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(error)


def nll(y_true: np.ndarray, p: np.ndarray, eps: float = 1e-7) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
