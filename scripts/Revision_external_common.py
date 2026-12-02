"""Shared input and graph routines for the external ADME(T) experiments."""
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd
from rdkit import Chem

from recap.data.datasets import ADMET_DATASETS
from recap.features.blocks import FAMILIES, family_fn
from recap.paths import TDC_ROOT


def source_file(directory, filename, url, expected):
    """Use a local copy or fetch the published bytes and verify their SHA-256."""
    path = Path(directory) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(url, timeout=90) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Unexpected source checksum for {url}")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            out.write(content)
        Path(out.name).replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected checksum for {path}")
    return path


def canonical(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else None


def tdc_identities():
    """Exact canonical matches across all TDC train/validation and test molecules."""
    smiles = set()
    for dataset in ADMET_DATASETS:
        for name in ('train_val.csv', 'test.csv'):
            table = pd.read_csv(TDC_ROOT / 'admet_group' / dataset / name)
            column = 'Drug' if 'Drug' in table else 'SMILES'
            smiles.update(table[column])
    return {identity for smi in smiles if (identity := canonical(smi)) is not None}


def feature_matrix(smiles):
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    blocks = [np.stack([family_fn(f)(mol) for mol in mols]) for f in FAMILIES]
    return np.column_stack(blocks).astype(np.float32)
