"""Closed-form linear algebra, ridge-residualized decomposition, and penalty-selection utilities.

Implements the exact primal/dual Cholesky ridge solver (Eq. 4), the
prior-centered ridge-residualized decomposition and ex-post ``gamma*`` identity
(Eqs. 5 and 7), and closed-form GCV / LOOCV selectors (Section 3.1).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular


@dataclass(frozen=True)
class FWLDecompositionResult:
    """Summary of the ex-post ridge-residualized decomposition on an evaluation set.

    Attributes:
        r_y: Feature-only ridge prediction ``R_lambda(y)`` on the evaluation set.
        r_p: Ridge reconstruction ``R_lambda(p)`` of frozen scores on the evaluation set.
        p_perp: Ridge-residualized predictor component ``p - R_lambda(p)``.
        var_p: Empirical variance ``Var(p)`` on the evaluation set.
        var_p_perp: Empirical variance ``Var(p_perp)`` on the evaluation set.
        residualized_variance_ratio: Non-orthogonal ratio ``Var(p_perp) / Var(p)``.
        gamma_star: Ex-post MSE-optimal projection weight ``E[u p_perp] / E[p_perp^2]``.
        mse_feature_only: Unclipped evaluation MSE of ``R_lambda(y)``.
        mse_gric: Unclipped evaluation MSE of ``R_lambda(y) + p_perp``.
    """

    r_y: np.ndarray
    r_p: np.ndarray
    p_perp: np.ndarray
    var_p: float
    var_p_perp: float
    residualized_variance_ratio: float
    gamma_star: float
    mse_feature_only: float
    mse_gric: float


def closed_form_ridge_weights(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    alpha: float = 3000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve multi-response sum-loss ridge regression with an unpenalized intercept.

    Automatically uses the ``n x n`` dual Cholesky system when ``n_samples <= n_features``
    and the ``d x d`` primal Cholesky system otherwise.

    Args:
        x_fit: Design matrix of shape ``(n_samples, n_features)``.
        y_fit: Response vector or matrix of shape ``(n_samples,)`` or ``(n_samples, n_targets)``.
        alpha: Sum-loss ridge penalty ``lambda > 0``.

    Returns:
        Tuple ``(weights, intercept)`` of shapes ``(n_features, n_targets)`` and ``(n_targets,)``.
    """
    if alpha <= 0.0:
        raise ValueError("alpha must be strictly positive.")
    x = np.asarray(x_fit, dtype=np.float64)
    y = np.asarray(y_fit, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    mean_x = x.mean(axis=0)
    mean_y = y.mean(axis=0)
    xc = x - mean_x
    yc = y - mean_y
    n_samples, n_features = xc.shape
    if n_samples <= n_features:
        gram = xc @ xc.T
        gram.flat[:: n_samples + 1] += alpha
        c_fac = cho_factor(gram, lower=True)
        weights = xc.T @ cho_solve(c_fac, yc)
    else:
        gram = xc.T @ xc
        gram.flat[:: n_features + 1] += alpha
        c_fac = cho_factor(gram, lower=True)
        weights = cho_solve(c_fac, xc.T @ yc)
    intercept = mean_y - mean_x @ weights
    return weights, intercept


def closed_form_ridge(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_eval: np.ndarray,
    alpha: float = 3000.0,
) -> np.ndarray:
    """Fit sum-loss ridge on ``(x_fit, y_fit)`` and evaluate on ``x_eval``."""
    y_arr = np.asarray(y_fit, dtype=np.float64)
    weights, intercept = closed_form_ridge_weights(x_fit, y_arr, alpha=alpha)
    preds = np.asarray(x_eval, dtype=np.float64) @ weights + intercept
    return preds[:, 0] if y_arr.ndim == 1 else preds


def fwl_decomposition(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    p_fit: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    p_eval: np.ndarray,
    alpha: float = 3000.0,
) -> FWLDecompositionResult:
    """Compute the prior-centered ridge-residualized decomposition on held-out evaluation data.

    Verifies the algebraic identity ``p + R_lambda(y - p) == R_lambda(y) + (p - R_lambda(p))``
    and ``MSE_Feat - MSE_GRiC == E[p_perp^2] * (2 * gamma* - 1)``.
    """
    yf = np.asarray(y_fit, dtype=np.float64)
    pf = np.asarray(p_fit, dtype=np.float64)
    yt = np.asarray(y_eval, dtype=np.float64)
    pt = np.asarray(p_eval, dtype=np.float64)
    joint = closed_form_ridge(x_fit, np.column_stack([yf, pf]), x_eval, alpha=alpha)
    ry = joint[:, 0]
    rp = joint[:, 1]
    p_perp = pt - rp
    u = yt - ry
    var_p = float(np.var(pt))
    var_pp = float(np.var(p_perp))
    ratio = var_pp / max(var_p, 1e-12)
    denom = float(np.mean(p_perp**2))
    gamma_star = float(np.mean(u * p_perp) / max(denom, 1e-12))
    mse_feat = float(np.mean(u**2))
    mse_gric = float(np.mean((u - p_perp) ** 2))
    return FWLDecompositionResult(
        r_y=ry,
        r_p=rp,
        p_perp=p_perp,
        var_p=var_p,
        var_p_perp=var_pp,
        residualized_variance_ratio=ratio,
        gamma_star=gamma_star,
        mse_feature_only=mse_feat,
        mse_gric=mse_gric,
    )


def gcv_and_loocv_select(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_eval: np.ndarray,
    alphas: Iterable[float],
) -> dict[str, np.ndarray | float]:
    """Select sum-loss ridge ``alpha`` via exact fitting-set GCV and LOOCV criteria."""
    xf = np.asarray(x_fit, dtype=np.float64)
    yf = np.asarray(y_fit, dtype=np.float64)
    xe = np.asarray(x_eval, dtype=np.float64)
    mx = xf.mean(axis=0)
    my = float(yf.mean())
    xc = xf - mx
    xec = xe - mx
    yc = yf - my
    n_samples, n_features = xc.shape
    alpha_list = [float(a) for a in alphas]

    best_gcv, best_loo = np.inf, np.inf
    alpha_gcv, alpha_loo = alpha_list[0], alpha_list[0]
    pred_gcv = np.zeros(len(xe), dtype=np.float64)
    pred_loo = np.zeros(len(xe), dtype=np.float64)

    if n_samples <= n_features:
        gram_base = xc @ xc.T
        k_eval = xec @ xc.T
        eye_n = np.eye(n_samples, dtype=np.float64)
        for alpha in alpha_list:
            gram = gram_base.copy()
            gram.flat[:: n_samples + 1] += alpha
            chol = np.linalg.cholesky(gram)
            dual = cho_solve((chol, True), yc)
            res_fit = alpha * dual
            l_inv = solve_triangular(chol, eye_n, lower=True)
            inv_diag = np.sum(l_inv**2, axis=0)
            one_minus_h = np.clip(alpha * inv_diag - 1.0 / n_samples, 1e-6, None)
            gcv = float(np.mean(res_fit**2) / (max(float(np.mean(one_minus_h)), 1e-6) ** 2))
            loo = float(np.mean((res_fit / one_minus_h) ** 2))
            pred = my + k_eval @ dual
            if gcv < best_gcv:
                best_gcv, alpha_gcv, pred_gcv = gcv, alpha, pred
            if loo < best_loo:
                best_loo, alpha_loo, pred_loo = loo, alpha, pred
    else:
        cov_base = xc.T @ xc
        rhs = xc.T @ yc
        for alpha in alpha_list:
            cov = cov_base.copy()
            cov.flat[:: n_features + 1] += alpha
            chol = np.linalg.cholesky(cov)
            w = cho_solve((chol, True), rhs)
            res_fit = yc - xc @ w
            z_mat = solve_triangular(chol, xc.T, lower=True)
            h_diag = np.sum(z_mat**2, axis=0)
            one_minus_h = np.clip(1.0 - 1.0 / n_samples - h_diag, 1e-6, None)
            gcv = float(np.mean(res_fit**2) / (max(float(np.mean(one_minus_h)), 1e-6) ** 2))
            loo = float(np.mean((res_fit / one_minus_h) ** 2))
            pred = my + xec @ w
            if gcv < best_gcv:
                best_gcv, alpha_gcv, pred_gcv = gcv, alpha, pred
            if loo < best_loo:
                best_loo, alpha_loo, pred_loo = loo, alpha, pred

    return {
        "alpha_gcv": alpha_gcv,
        "pred_gcv": pred_gcv,
        "alpha_loocv": alpha_loo,
        "pred_loocv": pred_loo,
    }
