"""RDKit-backed molecular feature functions (one per family).

Each function returns a fixed-length float32 vector; invalid descriptor values are
NaN (handled later by train-only median imputation in the preprocess module).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdReducedGraphs

RDLogger.DisableLog("rdApp.warning")


def mol_from_smiles(smiles: str) -> Chem.Mol | None:
    if not isinstance(smiles, str) or not smiles:
        return None
    return Chem.MolFromSmiles(smiles)


# --- RDKit 2D descriptors ---------------------------------------------------
@lru_cache(maxsize=1)
def rdkit2d_feature_names() -> tuple[str, ...]:
    return tuple(name for name, _fn in Descriptors.descList)


def rdkit2d_features(mol: Chem.Mol | None) -> np.ndarray:
    values = np.full(len(rdkit2d_feature_names()), np.nan, dtype=np.float64)
    if mol is None:
        return _finite_or_nan(values)
    for idx, (_name, fn) in enumerate(Descriptors.descList):
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                values[idx] = fn(mol)
        except Exception:
            values[idx] = np.nan
    return _finite_or_nan(values)


# --- Morgan / ECFP bits -----------------------------------------------------
def ecfp_feature_names(n_bits: int = 1024) -> tuple[str, ...]:
    return tuple(f"ecfp{n_bits}_{i:04d}" for i in range(n_bits))


def ecfp_bits(mol: Chem.Mol | None, n_bits: int = 1024, radius: int = 2) -> np.ndarray:
    out = np.zeros(n_bits, dtype=np.float32)
    if mol is None:
        out[:] = np.nan
        return out
    bv = _morgan_generator(n_bits, radius).GetFingerprint(mol)
    DataStructs.ConvertToNumpyArray(bv, out)
    return out


# --- MACCS keys -------------------------------------------------------------
def maccs_feature_names() -> tuple[str, ...]:
    return tuple(f"maccs_{i:03d}" for i in range(167))


def maccs_bits(mol: Chem.Mol | None) -> np.ndarray:
    out = np.zeros(167, dtype=np.float32)
    if mol is None:
        out[:] = np.nan
        return out
    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), out)
    return out


# --- Avalon bits ------------------------------------------------------------
def avalon_feature_names(n_bits: int = 1024) -> tuple[str, ...]:
    return tuple(f"avalon{n_bits}_{i:04d}" for i in range(n_bits))


def avalon_bits(mol: Chem.Mol | None, n_bits: int = 1024) -> np.ndarray:
    out = np.zeros(n_bits, dtype=np.float32)
    if mol is None:
        out[:] = np.nan
        return out
    DataStructs.ConvertToNumpyArray(pyAvalonTools.GetAvalonFP(mol, nBits=n_bits), out)
    return out


# --- ErG pharmacophore ------------------------------------------------------
def erg_feature_names() -> tuple[str, ...]:
    return tuple(f"erg_{i:03d}" for i in range(315))


def erg_features(mol: Chem.Mol | None) -> np.ndarray:
    values = np.full(315, np.nan, dtype=np.float32)
    if mol is None:
        return values
    try:
        raw = np.asarray(rdReducedGraphs.GetErGFingerprint(mol), dtype=np.float32)
    except Exception:
        return values
    if raw.shape[0] != 315:
        raise ValueError(f"Unexpected ErG length: {raw.shape[0]}")
    return _finite_or_nan(raw)


# --- helpers ----------------------------------------------------------------
def _finite_or_nan(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32, copy=False)
    values[~np.isfinite(values)] = np.nan
    return values


@lru_cache(maxsize=8)
def _morgan_generator(n_bits: int, radius: int):
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
