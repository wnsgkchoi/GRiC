"""Unit tests for the public ``gric`` library API and algebraic identities."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from gric import (
    DEFAULT_RIDGE_ALPHA,
    PROBABILITY_CLIP_EPS,
    FreeSlopeGRiC,
    GRiC,
    LogitOffsetGRiC,
    ManualPreprocessor,
    closed_form_ridge,
    compute_molecular_features,
    fwl_decomposition,
    gcv_and_loocv_select,
)


def test_gric_primal_and_dual_match_sklearn_ridge() -> None:
    rng = np.random.default_rng(7)
    for n_samples, n_features in ((24, 60), (80, 20)):
        x = rng.normal(size=(n_samples, n_features))
        y = rng.normal(size=n_samples)
        p = 0.7 * y + rng.normal(scale=0.3, size=n_samples)
        x_te = rng.normal(size=(15, n_features))
        p_te = rng.normal(size=15)

        est = GRiC(task="regression", alpha=DEFAULT_RIDGE_ALPHA).fit(x, y, p)
        pre = ManualPreprocessor()
        x_tr_std = pre.fit_transform(x)
        x_te_std = pre.transform(x_te)
        ref = p_te + Ridge(alpha=DEFAULT_RIDGE_ALPHA).fit(x_tr_std, y - p).predict(x_te_std)
        np.testing.assert_allclose(est.predict(x_te, p_te), ref, rtol=1e-5, atol=1e-5)


def test_fwl_identity_and_gamma_star_criterion() -> None:
    rng = np.random.default_rng(19)
    x_fit = rng.normal(size=(40, 25))
    y_fit = rng.normal(size=40)
    p_fit = 0.6 * y_fit + rng.normal(scale=0.5, size=40)
    x_ev = rng.normal(size=(30, 25))
    y_ev = rng.normal(size=30)
    p_ev = 0.6 * y_ev + rng.normal(scale=0.5, size=30)

    res = fwl_decomposition(x_fit, y_fit, p_fit, x_ev, y_ev, p_ev, alpha=100.0)
    gric_direct = p_ev + closed_form_ridge(x_fit, y_fit - p_fit, x_ev, alpha=100.0)
    np.testing.assert_allclose(gric_direct, res.r_y + res.p_perp, rtol=1e-10, atol=1e-10)
    lhs = res.mse_feature_only - res.mse_gric
    rhs = float(np.mean(res.p_perp**2)) * (2.0 * res.gamma_star - 1.0)
    assert abs(lhs - rhs) < 1e-11


def test_free_slope_and_clipped_gamma_corrector() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(50, 12))
    true_signal = rng.normal(size=50)
    p_overscaled = 4.0 * true_signal
    y = true_signal + 0.05 * rng.normal(size=50)

    free_est = FreeSlopeGRiC(task="regression", alpha=100.0).fit(x, y, p_overscaled)
    assert 0.15 < free_est.gamma_ < 0.35

    clip_est = FreeSlopeGRiC(task="regression", alpha=100.0, clip_gamma=(0.5, 1.0)).fit(x, y, p_overscaled)
    assert clip_est.gamma_ == pytest.approx(0.5)

    shrink_est = FreeSlopeGRiC(
        task="regression", alpha=100.0, slope_penalty=30.0, preprocess=False
    ).fit(x, y, p_overscaled)
    free_raw = FreeSlopeGRiC(task="regression", alpha=100.0, preprocess=False).fit(x, y, p_overscaled)
    assert free_raw.gamma_ < shrink_est.gamma_ < 1.0
    p_std = (p_overscaled - p_overscaled.mean()) / p_overscaled.std()
    scale = np.sqrt(100.0 / 30.0)
    aug = np.column_stack([x, scale * p_std])
    ref_pred = p_overscaled + Ridge(alpha=100.0).fit(aug, y - p_overscaled).predict(aug)
    np.testing.assert_allclose(shrink_est.predict(x, p_overscaled), ref_pred, rtol=1e-5, atol=1e-5)


def test_logit_offset_gric_produces_strictly_bounded_probabilities() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(60, 10))
    logits = 1.5 * x[:, 0] - 1.0 * x[:, 1]
    y = (logits + rng.normal(scale=0.5, size=60) > 0).astype(int)
    base_prob = np.clip(1.0 / (1.0 + np.exp(-0.3 * logits)), PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)

    clf = LogitOffsetGRiC(alpha=50.0).fit(x, y, base_prob)
    assert clf.converged_
    probs = clf.predict_proba(x, base_prob)
    assert np.all((probs > 0.0) & (probs < 1.0))


def test_gcv_and_loocv_select_valid_alpha() -> None:
    rng = np.random.default_rng(5)
    x_fit = rng.normal(size=(30, 45))
    y_fit = x_fit[:, 0] + 0.2 * rng.normal(size=30)
    x_ev = rng.normal(size=(10, 45))
    out = gcv_and_loocv_select(x_fit, y_fit, x_ev, [1.0, 10.0, 100.0, 1000.0])
    assert out["alpha_gcv"] in {1.0, 10.0, 100.0, 1000.0}
    assert out["alpha_loocv"] in {1.0, 10.0, 100.0, 1000.0}
    assert np.asarray(out["pred_gcv"]).shape == (10,)


def test_compute_molecular_features_five_families() -> None:
    feats = compute_molecular_features(["CCO", "c1ccccc1", "CC(=O)O"])
    assert feats.shape == (3, 2738)
    assert feats.dtype == np.float32
    with pytest.raises(ValueError, match="Invalid SMILES"):
        compute_molecular_features(["not_a_smiles"])


def test_lightweight_import_without_rdkit_or_torch() -> None:
    import os
    from pathlib import Path
    import subprocess
    import sys

    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env = os.environ.copy()
    env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import sys; sys.modules['rdkit'] = None; sys.modules['torch'] = None; "
        "import numpy as np; from gric import GRiC, FreeSlopeGRiC, LogitOffsetGRiC, fwl_decomposition; "
        "rng = np.random.default_rng(0); x = rng.normal(size=(20, 8)); y = rng.normal(size=20); p = 0.5 * y; "
        "out = GRiC(task='regression').fit(x, y, p).predict(x, p); assert out.shape == (20,)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, proc.stderr
