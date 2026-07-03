"""Backbone + hyperparameter configurations for the robustness analysis (RQ5).

Mirrors the prior paper's sweep so reviewers' two standard objections are covered:
  - "did you try stronger GNNs?"   -> GAT/SAGE/GIN + AttentiveFP/GINE/D-MPNN
  - "did the GNN converge / is depth/training enough?" -> epoch + width sweep on GCN

Each entry is a dict of GnnConfig kwargs; the cache_version is the entry's key.
"""

from __future__ import annotations

BACKBONES: dict[str, dict] = {
    # primary
    "gcn": dict(architecture="gcn", hidden_dim=128, epochs=20, n_layers=2),
    # general-purpose encoders
    "gat": dict(architecture="gat", hidden_dim=128, epochs=20, n_layers=2),
    "sage": dict(architecture="sage", hidden_dim=128, epochs=20, n_layers=2),
    "gin": dict(architecture="gin", hidden_dim=128, epochs=20, n_layers=2),
    # strong / molecule-specific encoders
    "gcn_wide": dict(architecture="gcn", hidden_dim=256, epochs=50, n_layers=2),
    "attentivefp": dict(architecture="attentivefp", hidden_dim=128, epochs=30, n_layers=2, n_timesteps=2),
    "attentivefp_deep": dict(architecture="attentivefp", hidden_dim=128, epochs=50, n_layers=4, n_timesteps=3),
    "gine_deep": dict(architecture="gine", hidden_dim=128, epochs=50, n_layers=4),
    "dmpnn": dict(architecture="dmpnn", hidden_dim=128, epochs=50, n_layers=4),
    # convergence / training-budget sweep on the primary GCN
    "gcn_ep10": dict(architecture="gcn", hidden_dim=128, epochs=10, n_layers=2),
    "gcn_ep50": dict(architecture="gcn", hidden_dim=128, epochs=50, n_layers=2),
    "gcn_ep100": dict(architecture="gcn", hidden_dim=128, epochs=100, n_layers=2),
}

# Backbones verified (in the prior paper) to be genuinely stronger than the main GCN.
STRONG_BACKBONES = ("attentivefp", "attentivefp_deep", "gine_deep", "dmpnn")
ROBUSTNESS_SEEDS = tuple(range(5))  # 5-seed sweep (vs 30 for the primary headline)
