"""GRiC: Post-hoc in-sample residual correction for frozen molecular predictors.

This package provides scikit-learn-style estimators and closed-form linear
algebra utilities for adapting frozen molecular property predictors using
standardized RDKit descriptors:

- :class:`GRiC`: Unit-weight (``gamma = 1``) closed-form ridge residual corrector.
- :class:`FreeSlopeGRiC`: Semi-penalized joint corrector estimating ``gamma``
  alongside ridge-penalized descriptors (unconstrained or clipped to ``[0, 1]``).
- :class:`LogitOffsetGRiC`: ``L2``-penalized binary cross-entropy logit-offset
  classifier avoiding probability-space boundary clipping.
- :class:`ManualPreprocessor`: Fitting-pool median imputation, 1st/99th percentile
  winsorization, and zero-mean unit-variance standardization.
- :func:`compute_molecular_features`: 2,738-column five-family RDKit feature bank.
- :func:`fwl_decomposition`: Ridge-residualized variance-ratio and ex-post
  ``gamma*`` accounting (Eqs. 5 and 7).
"""

from __future__ import annotations

from gric.correctors import (
    DEFAULT_RIDGE_ALPHA,
    PROBABILITY_CLIP_EPS,
    FreeSlopeGRiC,
    GRiC,
    LogitOffsetGRiC,
)
from gric.diagnostics import (
    FWLDecompositionResult,
    closed_form_ridge,
    closed_form_ridge_weights,
    fwl_decomposition,
    gcv_and_loocv_select,
)
from gric.features import (
    FEATURE_FAMILIES,
    ManualPreprocessor,
    compute_molecular_features,
)

__version__ = "1.2.0"

__all__ = [
    "DEFAULT_RIDGE_ALPHA",
    "FEATURE_FAMILIES",
    "FWLDecompositionResult",
    "FreeSlopeGRiC",
    "GRiC",
    "LogitOffsetGRiC",
    "ManualPreprocessor",
    "PROBABILITY_CLIP_EPS",
    "__version__",
    "closed_form_ridge",
    "closed_form_ridge_weights",
    "compute_molecular_features",
    "fwl_decomposition",
    "gcv_and_loocv_select",
]
