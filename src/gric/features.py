"""Molecular descriptor extraction and fitting-pool preprocessing utilities.

Provides a clean public API for computing the 2,738-column five-family RDKit
descriptor bank used by GRiC (ECFP4 1024, MACCS 167, Avalon 1024, ErG 315, and
RDKit 2D descriptors 208; Supplementary Table S2).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from recap.preprocess.manual import ManualPreprocessor

FEATURE_FAMILIES: tuple[str, ...] = ("ecfp", "maccs", "avalon", "erg", "rdkit2d")


def compute_molecular_features(
    smiles_list: Sequence[str],
    families: Sequence[str] | None = None,
) -> np.ndarray:
    """Compute concatenated RDKit descriptor vectors for a sequence of SMILES strings.

    Args:
        smiles_list: Sequence of valid molecular SMILES strings.
        families: Optional subset of ``("ecfp", "maccs", "avalon", "erg", "rdkit2d")``.
            Defaults to all five families (2,738 columns).

    Returns:
        Float32 array of shape ``(len(smiles_list), n_descriptors)``.

    Raises:
        ImportError: If ``rdkit`` is not installed in the active environment.
        ValueError: If an unknown family is requested or a SMILES string fails to parse.
    """
    try:
        from rdkit import Chem
        from recap.features.blocks import family_fn
    except ImportError as exc:
        raise ImportError(
            "RDKit is required for compute_molecular_features; install `rdkit` or `pip install 'gric[chem]'`."
        ) from exc

    chosen = tuple(families) if families is not None else FEATURE_FAMILIES
    unknown = set(chosen) - set(FEATURE_FAMILIES)
    if unknown:
        raise ValueError(f"Unknown descriptor families: {sorted(unknown)}")
    mols = []
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"Invalid SMILES at index {idx}: {smi!r}")
        mols.append(mol)
    if not mols:
        raise ValueError("smiles_list must contain at least one molecule.")
    blocks = [np.stack([family_fn(fam)(mol) for mol in mols]) for fam in chosen]
    return np.column_stack(blocks).astype(np.float32)


__all__ = ["FEATURE_FAMILIES", "ManualPreprocessor", "compute_molecular_features"]
