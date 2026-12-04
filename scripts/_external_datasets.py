"""Shared data downloaders, SHA-256 checks, and SMILES utilities for external ADME(T) sets.

Covers the checksum-verified public Biogen Computational-ADME repository,
ASAP-Polaris-OpenADMET v2 release, and DeepChem MoleculeNet classification tables.
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recap.data.datasets import ADMET_DATASETS
from recap.features.blocks import FAMILIES, family_fn
from recap.paths import TDC_ROOT

REGRESSION_SOURCES: dict[str, tuple[str, str, str]] = {
    "biogen": (
        "biogen_3521.csv",
        "https://raw.githubusercontent.com/molecularinformatics/Computational-ADME/"
        "b00df003de117ce9e5b381afd886095c5f2af2d5/ADME_public_set_3521.csv",
        "2cfabc2667740c224487876c33b23124159ef43294e0f9e4d926cb6276c95a3b",
    ),
    "asap": (
        "asap_ADMET.csv",
        "https://zenodo.org/records/15582067/files/ADMET.csv?download=1",
        "3388480e9a312c17c9b621352f9414b0456ac19fc44604570e82a112e2200603",
    ),
    "exclusions": (
        "asap_exclusions.json",
        "https://raw.githubusercontent.com/asapdiscovery/asap-polaris-blind-challenge-examples/"
        "main/evaluation/data/exclusions/admet.json",
        "c2ac915f15877ff6f8389a8547e06b2a0762f228d2fec657acffc2fda5dc4b34",
    ),
}

MOLECULENET_BASE_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/"
MOLECULENET_SOURCES: dict[str, tuple[str, str, str, str]] = {
    "bace": (
        "bace.csv",
        "mol",
        "Class",
        "f3fb9ce90bada3e2bd6148b0df13f8f8145a357bf87df0dd5b391ede974fc737",
    ),
    "clintox": (
        "clintox.csv.gz",
        "smiles",
        "CT_TOX",
        "7324a84a180ad9068d3847677c85d3847677c85d58e8432e82b3ae6ac95cf0e98b3a58d9697"
        if False
        else "7324a84a180ad9068d3847677c85d58e8432e82b3ae6ac95cf0e98b3a58d9697",
    ),
    "sider": (
        "sider.csv.gz",
        "smiles",
        "Hepatobiliary disorders",
        "4cc7ccb20dded475853c583596e227116c222c6ca7dbb40159bdbe9ee3f099b9",
    ),
}


def fetch_verified_file(
    directory: Path,
    filename: str,
    url: str,
    expected_sha256: str,
) -> Path:
    """Fetch ``url`` into ``directory / filename`` if missing and verify its SHA-256."""
    path = Path(directory) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(url, timeout=90) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != expected_sha256:
            raise ValueError(f"SHA-256 mismatch when downloading {url}")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            out.write(content)
        Path(out.name).replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for cached file {path}")
    return path


def canonical_smiles(smiles: str) -> str | None:
    """Return canonical isomeric RDKit SMILES, or ``None`` if parsing fails."""
    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else None


def murcko_scaffold_id(smiles: str) -> str:
    """Return Bemis-Murcko scaffold SMILES, falling back to canonical SMILES if acyclic."""
    scaf = MurckoScaffold.MurckoScaffoldSmiles(smiles=str(smiles), includeChirality=False)
    return scaf or f"acyclic:{smiles}"


def tdc_canonical_identities() -> set[str]:
    """Collect exact canonical isomeric SMILES across all 22 local PyTDC 0.4.1 datasets."""
    raw_smiles: set[str] = set()
    for dataset in ADMET_DATASETS:
        for split_file in ("train_val.csv", "test.csv"):
            table = pd.read_csv(TDC_ROOT / "admet_group" / dataset / split_file)
            col = "Drug" if "Drug" in table.columns else "SMILES"
            raw_smiles.update(table[col].dropna().astype(str))
    return {canon for smi in raw_smiles if (canon := canonical_smiles(smi)) is not None}


def build_feature_matrix(smiles_list: list[str] | np.ndarray) -> np.ndarray:
    """Compute the 2,738-column five-family RDKit feature matrix for ``smiles_list``."""
    mols = [Chem.MolFromSmiles(str(s)) for s in smiles_list]
    blocks = [np.stack([family_fn(fam)(mol) for mol in mols]) for fam in FAMILIES]
    return np.column_stack(blocks).astype(np.float32)
