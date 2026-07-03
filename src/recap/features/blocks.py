"""Manual feature blocks as a complexity ladder.

Only five *families* are ever computed and cached. Blocks are defined as ordered
lists of families and are assembled by concatenation at load time, so no feature
is ever computed twice.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from rdkit import Chem

from recap.features.rdkit_features import (
    avalon_bits,
    avalon_feature_names,
    ecfp_bits,
    ecfp_feature_names,
    erg_feature_names,
    erg_features,
    maccs_bits,
    maccs_feature_names,
    rdkit2d_feature_names,
    rdkit2d_features,
)

FeatureFn = Callable[[Chem.Mol | None], np.ndarray]

# The atomic feature families that get computed and cached on disk.
FAMILIES: tuple[str, ...] = ("rdkit2d", "ecfp", "maccs", "avalon", "erg")

_FAMILY_FN: dict[str, FeatureFn] = {
    "rdkit2d": rdkit2d_features,
    "ecfp": lambda m: ecfp_bits(m, n_bits=1024, radius=2),
    "maccs": maccs_bits,
    "avalon": lambda m: avalon_bits(m, n_bits=1024),
    "erg": erg_features,
}

_FAMILY_NAMES: dict[str, Callable[[], tuple[str, ...]]] = {
    "rdkit2d": rdkit2d_feature_names,
    "ecfp": lambda: ecfp_feature_names(1024),
    "maccs": maccs_feature_names,
    "avalon": lambda: avalon_feature_names(1024),
    "erg": erg_feature_names,
}

# Complexity ladder: 5 individual families + 3 cumulative combinations.
BLOCKS: dict[str, list[str]] = {
    "maccs": ["maccs"],
    "rdkit2d": ["rdkit2d"],
    "erg": ["erg"],
    "ecfp": ["ecfp"],
    "avalon": ["avalon"],
    "rdkit2d_ecfp": ["rdkit2d", "ecfp"],
    "rdkit2d_ecfp_maccs": ["rdkit2d", "ecfp", "maccs"],
    "all": ["rdkit2d", "ecfp", "maccs", "avalon", "erg"],
}


def family_fn(name: str) -> FeatureFn:
    return _FAMILY_FN[name]


def family_feature_names(name: str) -> tuple[str, ...]:
    return tuple(_FAMILY_NAMES[name]())


def block_families(block: str) -> list[str]:
    if block not in BLOCKS:
        raise ValueError(f"Unknown feature block: {block}. Valid: {', '.join(BLOCKS)}")
    return BLOCKS[block]


def parse_blocks(raw: str) -> list[str]:
    if raw == "all_blocks":
        return list(BLOCKS)
    names = [p.strip() for p in raw.split(",") if p.strip()]
    unknown = sorted(set(names) - set(BLOCKS))
    if unknown:
        raise ValueError(f"Unknown feature block(s): {unknown}")
    return names
