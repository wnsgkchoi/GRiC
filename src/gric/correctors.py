"""Post-hoc linear residual correctors for frozen scalar molecular predictors.

Implements the primary unit-weight in-sample ridge corrector (:class:`GRiC`,
Methods Section 2.1), the semi-penalized free-slope ridge readout
(:class:`FreeSlopeGRiC`, Methods Section 2.2), and the ``L2``-penalized binary
cross-entropy logit-offset model (:class:`LogitOffsetGRiC`, Results Section 3.4).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_consistent_length, column_or_1d

from gric.diagnostics import closed_form_ridge_weights
from recap.preprocess.manual import ManualPreprocessor

TaskType = Literal["regression", "classification"]

DEFAULT_RIDGE_ALPHA: float = 3000.0
PROBABILITY_CLIP_EPS: float = 1e-6


def _validate_scores(
    scores: np.ndarray,
    task: TaskType,
    clip_eps: float = PROBABILITY_CLIP_EPS,
) -> np.ndarray:
    """Validate frozen scalar predictions and clip probabilities for binary tasks."""
    arr = np.asarray(column_or_1d(scores), dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Frozen predictor scores must be finite.")
    if task == "classification":
        if ((arr < 0.0) | (arr > 1.0)).any():
            raise ValueError("Classification requires post-sigmoid probabilities in [0, 1].")
        return np.clip(arr, clip_eps, 1.0 - clip_eps)
    return arr


class GRiC(BaseEstimator):
    """Unit-weight closed-form ridge residual corrector for frozen predictors.

    Fits an unpenalized intercept and ``L2``-penalized descriptor weights to
    in-sample residuals ``r = y - p`` under the sum-of-squares objective

    .. math::

        \\min_{w, b} \\sum_{i=1}^{n} (r_i - w^\\top m_i - b)^2 + \\alpha \\|w\\|_2^2,

    and predicts ``p + w^T m + b`` (clipped to ``[clip_eps, 1 - clip_eps]`` for
    binary classification).

    Args:
        task: Either ``"regression"`` or ``"classification"``.
        alpha: Sum-loss ridge penalty ``lambda`` (default ``3000.0``).
        clip_eps: Boundary clipping constant for binary probabilities.
        preprocess: If ``True`` (default), fit :class:`ManualPreprocessor` on raw
            features inside :meth:`fit`; set ``False`` only if features are already
            imputed, winsorized, and standardized.
    """

    def __init__(
        self,
        task: TaskType = "classification",
        alpha: float = DEFAULT_RIDGE_ALPHA,
        clip_eps: float = PROBABILITY_CLIP_EPS,
        preprocess: bool = True,
    ) -> None:
        if task not in ("regression", "classification"):
            raise ValueError("task must be 'regression' or 'classification'.")
        if alpha <= 0.0:
            raise ValueError("alpha must be strictly positive.")
        if not 0.0 < clip_eps < 0.5:
            raise ValueError("clip_eps must lie in (0, 0.5).")
        self.task = task
        self.alpha = float(alpha)
        self.clip_eps = float(clip_eps)
        self.preprocess = bool(preprocess)

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        base_scores: np.ndarray,
    ) -> GRiC:
        """Fit descriptor preprocessing and closed-form ridge weights on residuals.

        Args:
            features: Raw or standardized feature matrix of shape ``(n_samples, n_features)``.
            labels: Observed assay targets of shape ``(n_samples,)``.
            base_scores: Frozen predictor outputs on the same ``n_samples`` molecules.

        Returns:
            Fitted :class:`GRiC` estimator.
        """
        y = np.asarray(column_or_1d(labels), dtype=np.float64)
        p = _validate_scores(base_scores, self.task, self.clip_eps)
        x_raw = np.asarray(features, dtype=np.float64)
        if x_raw.ndim != 2:
            raise ValueError("features must be a 2D array of shape (n_samples, n_features).")
        check_consistent_length(x_raw, y, p)
        if self.task == "classification" and not np.isin(y, (0.0, 1.0)).all():
            raise ValueError("Classification requires binary labels in {0, 1}.")

        if self.preprocess:
            preprocessor = ManualPreprocessor()
            x_fit = np.asarray(preprocessor.fit_transform(x_raw), dtype=np.float64)
            self.preprocessing_: ManualPreprocessor | None = preprocessor
        else:
            x_fit = x_raw
            self.preprocessing_ = None

        residuals = y - p
        coef, intercept = closed_form_ridge_weights(x_fit, residuals[:, None], alpha=self.alpha)
        self.coef_: np.ndarray = coef[:, 0]
        self.intercept_: float = float(intercept[0])
        self.n_features_in_: int = int(x_fit.shape[1])
        return self

    def _transform_features(self, features: np.ndarray) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise NotFittedError("Call fit before predicting with GRiC.")
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected 2D features with {self.n_features_in_} columns.")
        if self.preprocessing_ is not None:
            return np.asarray(self.preprocessing_.transform(x), dtype=np.float64)
        return x

    def predict_correction(self, features: np.ndarray) -> np.ndarray:
        """Predict the additive descriptor offset ``g(m) = w^T m + b``."""
        x = self._transform_features(features)
        return x @ self.coef_ + self.intercept_

    def predict(self, features: np.ndarray, base_scores: np.ndarray) -> np.ndarray:
        """Add the fitted descriptor correction to frozen predictor scores."""
        p = _validate_scores(base_scores, self.task, self.clip_eps)
        offset = self.predict_correction(features)
        check_consistent_length(offset, p)
        combined = p + offset
        if self.task == "classification":
            combined = np.clip(combined, self.clip_eps, 1.0 - self.clip_eps)
        return combined.astype(np.float32)


class FreeSlopeGRiC(BaseEstimator):
    """Joint score-and-descriptor ridge readout with optional shrinkage toward ``gamma = 1``.

    Note:
        The Python parameter ``gamma`` corresponds to the scalar upstream
        weight ``alpha`` in the manuscript (Eq. 7).

    Minimizes ``sum_i (y_i - b - gamma * p_i - w^T m_i)^2 + slope_penalty * sigma_p^2 * (gamma - 1)^2 + alpha * ||w||_2^2``
    where ``slope_penalty = 0`` gives unconstrained ``Free-gamma``, ``slope_penalty > 0``
    shrinks ``gamma`` toward ``1`` while allowing adaptation (``Shrink-gamma``), and
    optional ``clip_gamma`` bounds ``gamma`` after FWL projection (e.g. ``(0.0, 1.0)``).

    Args:
        task: Either ``"regression"`` or ``"classification"``.
        alpha: Sum-loss ridge penalty on descriptor weights ``w``.
        slope_penalty: Non-negative penalty ``lambda_gamma`` shrinking ``gamma`` toward ``1``
            on standardized ``p`` (default ``0.0`` for unpenalized ``Free-gamma``).
        clip_gamma: Optional ``(min_gamma, max_gamma)`` bounds (e.g. ``(0.0, 1.0)``).
        clip_eps: Boundary clipping constant for binary probabilities.
        preprocess: Whether to fit :class:`ManualPreprocessor` inside :meth:`fit`.
    """

    def __init__(
        self,
        task: TaskType = "regression",
        alpha: float = DEFAULT_RIDGE_ALPHA,
        slope_penalty: float = 0.0,
        clip_gamma: tuple[float, float] | None = None,
        clip_eps: float = PROBABILITY_CLIP_EPS,
        preprocess: bool = True,
    ) -> None:
        if task not in ("regression", "classification"):
            raise ValueError("task must be 'regression' or 'classification'.")
        if alpha <= 0.0:
            raise ValueError("alpha must be strictly positive.")
        if slope_penalty < 0.0:
            raise ValueError("slope_penalty must be non-negative.")
        self.task = task
        self.alpha = float(alpha)
        self.slope_penalty = float(slope_penalty)
        self.clip_gamma = clip_gamma
        self.clip_eps = float(clip_eps)
        self.preprocess = bool(preprocess)

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        base_scores: np.ndarray,
    ) -> FreeSlopeGRiC:
        """Estimate ``gamma`` and descriptor weights via FWL projection."""
        y = np.asarray(column_or_1d(labels), dtype=np.float64)
        p = _validate_scores(base_scores, self.task, self.clip_eps)
        x_raw = np.asarray(features, dtype=np.float64)
        check_consistent_length(x_raw, y, p)

        if self.preprocess:
            preprocessor = ManualPreprocessor()
            x_fit = np.asarray(preprocessor.fit_transform(x_raw), dtype=np.float64)
            self.preprocessing_: ManualPreprocessor | None = preprocessor
        else:
            x_fit = x_raw
            self.preprocessing_ = None

        targets = np.column_stack([y, p])
        weights, intercepts = closed_form_ridge_weights(x_fit, targets, alpha=self.alpha)
        ry_fit = x_fit @ weights[:, 0] + intercepts[0]
        rp_fit = x_fit @ weights[:, 1] + intercepts[1]
        sy = y - ry_fit
        sp = p - rp_fit
        pc = p - float(p.mean())
        p_var = float(np.var(p))
        denom = float(pc @ sp) + self.slope_penalty * p_var
        if self.slope_penalty > 0.0:
            gamma = 1.0 + (float(pc @ (sy - sp)) / denom if denom > 1e-12 else 0.0)
        else:
            gamma = float((pc @ sy) / denom) if denom > 1e-12 else 0.0
        if self.clip_gamma is not None:
            gamma = float(np.clip(gamma, self.clip_gamma[0], self.clip_gamma[1]))

        self.gamma_: float = gamma
        self.coef_: np.ndarray = weights[:, 0] - gamma * weights[:, 1]
        self.intercept_: float = float(intercepts[0] - gamma * intercepts[1])
        self.n_features_in_: int = int(x_fit.shape[1])
        return self

    def predict(self, features: np.ndarray, base_scores: np.ndarray) -> np.ndarray:
        """Predict combined outputs on new molecules."""
        if not hasattr(self, "coef_"):
            raise NotFittedError("Call fit before predicting with FreeSlopeGRiC.")
        p = _validate_scores(base_scores, self.task, self.clip_eps)
        x = np.asarray(features, dtype=np.float64)
        if self.preprocessing_ is not None:
            x = np.asarray(self.preprocessing_.transform(x), dtype=np.float64)
        check_consistent_length(x, p)
        pred = self.gamma_ * p + x @ self.coef_ + self.intercept_
        if self.task == "classification":
            pred = np.clip(pred, self.clip_eps, 1.0 - self.clip_eps)
        return pred.astype(np.float32)


class LogitOffsetGRiC(BaseEstimator):
    """Penalized binary cross-entropy logit-offset corrector for binary endpoints.

    Minimizes summed binary cross-entropy with ``(alpha / 2) * ||w||_2^2`` penalty:

    .. math::

        \\sum_{i=1}^{n} \\mathrm{BCE}\\bigl(y_i, \\sigma(\\mathrm{logit}(C(p_i)) + b + w^\\top m_i)\\bigr)
        + \\frac{\\alpha}{2} \\|w\\|_2^2

    using ``float64`` L-BFGS-B optimization, producing strictly bounded
    probabilities in ``(0, 1)`` without post-hoc clipping.

    Args:
        alpha: Penalty constant matching the gradient scale of sum-loss ridge.
        clip_eps: Probability clipping epsilon before taking ``logit(C(p))``.
        max_iter: Maximum L-BFGS-B iterations.
        preprocess: Whether to fit :class:`ManualPreprocessor` inside :meth:`fit`.
    """

    def __init__(
        self,
        alpha: float = DEFAULT_RIDGE_ALPHA,
        clip_eps: float = PROBABILITY_CLIP_EPS,
        max_iter: int = 500,
        preprocess: bool = True,
    ) -> None:
        if alpha <= 0.0:
            raise ValueError("alpha must be strictly positive.")
        self.alpha = float(alpha)
        self.clip_eps = float(clip_eps)
        self.max_iter = int(max_iter)
        self.preprocess = bool(preprocess)

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        base_scores: np.ndarray,
    ) -> LogitOffsetGRiC:
        """Fit the logit-space descriptor offset via float64 L-BFGS-B."""
        y = np.asarray(column_or_1d(labels), dtype=np.float64)
        if not np.isin(y, (0.0, 1.0)).all():
            raise ValueError("LogitOffsetGRiC requires binary labels in {0, 1}.")
        p = _validate_scores(base_scores, "classification", self.clip_eps)
        x_raw = np.asarray(features, dtype=np.float64)
        check_consistent_length(x_raw, y, p)

        if self.preprocess:
            preprocessor = ManualPreprocessor()
            x_fit = np.asarray(preprocessor.fit_transform(x_raw), dtype=np.float64)
            self.preprocessing_: ManualPreprocessor | None = preprocessor
        else:
            x_fit = x_raw
            self.preprocessing_ = None

        z_base = logit(p)
        n_features = x_fit.shape[1]
        alpha = self.alpha

        def objective_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            b = params[0]
            w = params[1:]
            eta = z_base + b + x_fit @ w
            prob = expit(eta)
            bce = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
            reg = 0.5 * alpha * float(w @ w)
            diff = prob - y
            grad = np.empty_like(params)
            grad[0] = float(diff.sum())
            grad[1:] = x_fit.T @ diff + alpha * w
            return bce + reg, grad

        init = np.zeros(n_features + 1, dtype=np.float64)
        res = minimize(
            objective_and_grad,
            init,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-12, "gtol": 1e-8},
        )
        self.intercept_: float = float(res.x[0])
        self.coef_: np.ndarray = res.x[1:].copy()
        self.n_features_in_: int = int(n_features)
        self.converged_: bool = bool(res.success)
        return self

    def predict_proba(self, features: np.ndarray, base_scores: np.ndarray) -> np.ndarray:
        """Predict calibrated positive-class probabilities in ``(0, 1)``."""
        if not hasattr(self, "coef_"):
            raise NotFittedError("Call fit before predicting with LogitOffsetGRiC.")
        p = _validate_scores(base_scores, "classification", self.clip_eps)
        x = np.asarray(features, dtype=np.float64)
        if self.preprocessing_ is not None:
            x = np.asarray(self.preprocessing_.transform(x), dtype=np.float64)
        check_consistent_length(x, p)
        return expit(logit(p) + self.intercept_ + x @ self.coef_).astype(np.float32)

    def predict(self, features: np.ndarray, base_scores: np.ndarray) -> np.ndarray:
        """Alias for :meth:`predict_proba` matching :class:`GRiC`'s score API."""
        return self.predict_proba(features, base_scores)
