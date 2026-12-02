"""Fit a molecular-feature correction to a frozen predictor's scores."""

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.utils.validation import check_consistent_length, column_or_1d

from recap.correction.residual import CLIP_EPS, apply_additive, residual_target
from recap.preprocess.manual import ManualPreprocessor


class GRiC:
    """Endpoint-specific residual corrector with a shared sum-loss ridge penalty.

    Pass raw molecular features and the frozen model's in-sample scores to fit.
    Classification scores must be post-sigmoid probabilities.
    """

    def __init__(self, task: str):
        if task not in ("regression", "classification"):
            raise ValueError("task must be 'regression' or 'classification'")
        self.task = task

    def _scores(self, scores):
        scores = column_or_1d(scores)
        if not np.isfinite(scores).all():
            raise ValueError("GNN scores must be finite")
        if self.task == "classification":
            if ((scores < 0) | (scores > 1)).any():
                raise ValueError("classification requires probabilities in [0, 1]")
            return np.clip(scores, CLIP_EPS, 1 - CLIP_EPS)
        return scores

    def fit(self, features, labels, fitting_scores):
        """Fit preprocessing and ridge on the supplied labeled molecules."""
        labels = column_or_1d(labels)
        scores = self._scores(fitting_scores)
        check_consistent_length(features, labels, scores)
        if self.task == "classification" and not np.isin(labels, (0, 1)).all():
            raise ValueError("classification requires binary labels")
        preprocessing = ManualPreprocessor()
        x = preprocessing.fit_transform(features)
        ridge = Ridge(alpha=3000.0).fit(x, residual_target(labels, scores))
        self.preprocessing_ = preprocessing
        self.ridge_ = ridge
        return self

    def predict(self, features, frozen_scores):
        """Add the fitted correction to the frozen model's predictions."""
        if not hasattr(self, "ridge_"):
            raise NotFittedError("Call fit before predicting with GRiC")
        scores = self._scores(frozen_scores)
        check_consistent_length(features, scores)
        adjustment = self.ridge_.predict(self.preprocessing_.transform(features))
        return apply_additive(scores, adjustment, 1.0, self.task)
