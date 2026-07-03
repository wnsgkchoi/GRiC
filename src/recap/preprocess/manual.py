"""Train-only manual-feature preprocessing.

The shared transform applied to every manual block before any readout: median
imputation, clipping to train 1st/99th percentiles, then standardization. All
statistics are fit on training rows only and applied unchanged to valid/test.
"""

from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class ManualPreprocessor:
    def __init__(self, clip_low: float = 0.01, clip_high: float = 0.99):
        if not 0.0 <= clip_low < clip_high <= 1.0:
            raise ValueError("require 0 <= clip_low < clip_high <= 1")
        self.clip_low = clip_low
        self.clip_high = clip_high

    def fit(self, x_train: np.ndarray) -> "ManualPreprocessor":
        x = np.asarray(x_train, dtype=np.float64)
        self.imputer_ = SimpleImputer(strategy="median")
        imputed = self.imputer_.fit_transform(x)
        self.clip_low_ = np.nanquantile(imputed, self.clip_low, axis=0)
        self.clip_high_ = np.nanquantile(imputed, self.clip_high, axis=0)
        self.scaler_ = StandardScaler().fit(np.clip(imputed, self.clip_low_, self.clip_high_))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = self.imputer_.transform(np.asarray(x, dtype=np.float64))
        x = np.clip(x, self.clip_low_, self.clip_high_)
        return self.scaler_.transform(x).astype(np.float32, copy=False)

    def fit_transform(self, x_train: np.ndarray) -> np.ndarray:
        return self.fit(x_train).transform(x_train)


def preprocess_manual(manual: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    """Fit preprocessing on train rows and apply to all rows."""
    return ManualPreprocessor().fit(manual[train_mask]).transform(manual)


def preprocess_encoder(h: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    """GNN-embedding preprocessing: train median-impute + standardize (no clip)."""
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_x = imputer.fit_transform(h[train_mask])
    scaler.fit(train_x)
    return scaler.transform(imputer.transform(h)).astype(np.float32, copy=False)


def preprocess_manual_typeaware(manual: np.ndarray, groups: np.ndarray,
                                train_mask: np.ndarray, clip_families=("rdkit2d",)) -> np.ndarray:
    """Type-aware preprocessing: families in `clip_families` get the 1/99 clip; sparse/binary
    fingerprint families are imputed+standardized without clipping (clipping zeroes out rare
    bits). `groups` is the per-column family label from load_features; stats fit on train only."""
    manual = np.asarray(manual, dtype=np.float32)
    groups = np.asarray(groups)
    out = np.empty_like(manual)
    for fam in np.unique(groups):
        cols = groups == fam
        lo, hi = (0.01, 0.99) if fam in clip_families else (0.0, 1.0)
        pp = ManualPreprocessor(lo, hi).fit(manual[train_mask][:, cols])
        out[:, cols] = pp.transform(manual[:, cols])
    return out
