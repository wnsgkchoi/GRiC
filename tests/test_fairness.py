"""Fairness / method-identity invariants that the paper's claims rest on.

- GRiC pins the GNN coefficient to exactly 1 (additive correction), and the
  learned-coefficient *ablation* genuinely frees it.
- The tier mapping keeps un-fixing out of the main table.
"""

import numpy as np

from recap.correction.residual import apply_additive, apply_learned_coef


def test_recap_fixes_gnn_coefficient_to_one():
    base = np.array([0.2, 0.5, 0.8, 1.3])
    corr = np.array([0.1, -0.1, 0.2, -0.3])
    out = apply_additive(base, corr, beta=1.0, task="regression")
    assert np.allclose(out, base + corr)  # coefficient on base is exactly 1


def test_recap_beta_scales_only_the_correction():
    base = np.array([1.0, 2.0, 3.0])
    corr = np.array([0.5, 0.5, 0.5])
    out = apply_additive(base, corr, beta=2.0, task="regression")
    assert np.allclose(out, base + 2.0 * corr)  # base stays at coeff 1, beta hits corr only


def test_learnedcoef_ablation_can_unfix_the_base():
    # base predicts y poorly at scale; freeing the base coefficient should NOT be forced to 1
    rng = np.random.default_rng(0)
    n = 200
    tr = np.zeros(2 * n, bool)
    tr[:n] = True
    y = rng.normal(size=2 * n)
    base_oof = 0.5 * y + rng.normal(scale=0.1, size=2 * n)  # base ~ 0.5*y -> optimal coeff ~2
    corr_oof = rng.normal(scale=0.1, size=2 * n)
    out = apply_learned_coef(base_oof, corr_oof, base_oof, corr_oof, y[tr], tr, "regression")
    # if it were pinned to 1 it would track base_oof; instead it rescales -> closer to y
    assert np.mean((out[tr] - y[tr]) ** 2) < np.mean((base_oof[tr] - y[tr]) ** 2)


def test_tier_mapping_keeps_unfix_out_of_main():
    from recap.experiments.primary import TIER

    assert TIER["recap"] == "main"
    assert TIER["recap_valtuned"] == "main"
    assert TIER["concat_tuned"] == "main"
    assert TIER["recap_learnedcoef"] == "ablation"  # un-fix is ablation, never promoted
    assert TIER["stacking_tuned"] == "tier2"
    assert TIER["avg"] == "tier2"


def test_fusion_tier_mapping():
    from recap.experiments.fusion import APPROXIMATE, IMPLEMENTED, OPERATORS, TIER

    for m in ("fh_gnn", "add_gnn", "mlfgnn", "krovex"):
        assert TIER[m] == "main"
    assert TIER["gated_ensemble"] == "tier2"
    assert set(IMPLEMENTED) == set(OPERATORS)  # every listed method is runnable
    assert set(APPROXIMATE) <= set(IMPLEMENTED)  # approximate reconstructions are implemented
