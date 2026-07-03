"""Filesystem layout.

Everything the project reads or writes lives **inside this repository** (or an
explicit RECAP_* override). No code path ever points at an external shared root.
"""

from __future__ import annotations

import os
from pathlib import Path

# src/recap/paths.py -> parents[2] == repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(os.environ.get("RECAP_DATA_ROOT", PROJECT_ROOT / "data"))
CACHE_ROOT = Path(os.environ.get("RECAP_CACHE_ROOT", PROJECT_ROOT / "cache"))
RESULTS_ROOT = Path(os.environ.get("RECAP_RESULTS_ROOT", PROJECT_ROOT / "results"))
# Rendered paper artefacts (LaTeX tables, figures) are written here. This directory is
# git-ignored local scratch (regenerable from the committed results CSVs), so the tables and
# figures themselves are never committed or archived to Zenodo.
PAPER_ROOT = Path(os.environ.get("RECAP_PAPER_ROOT", PROJECT_ROOT / "paper"))

TDC_ROOT = DATA_ROOT / "tdc"
SPLIT_ROOT = DATA_ROOT / "splits"
FEATURE_ROOT = DATA_ROOT / "features"
GNN_CACHE_ROOT = CACHE_ROOT / "gnn"
