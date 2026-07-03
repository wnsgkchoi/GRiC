"""Compute and cache the five manual feature families (workspace-internal).

One npz per (family, dataset) over all train_val+test rows, identified by
(source, source_row_id) so the loader can align them to any split. Combination
blocks are never cached — they are concatenated from these families at load time.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Iterable

import numpy as np
import pandas as pd

from recap.features.blocks import FAMILIES, family_feature_names, family_fn
from recap.features.rdkit_features import mol_from_smiles
from recap.paths import FEATURE_ROOT, TDC_ROOT

FEATURE_VERSION = "manual_blocks_v1"


def prepare_features(
    datasets: Iterable[str],
    families: Iterable[str] = FAMILIES,
    force: bool = False,
    workers: int = 1,
):
    out_root = FEATURE_ROOT / FEATURE_VERSION
    out_root.mkdir(parents=True, exist_ok=True)
    tasks = [(family, dataset, force) for family in families for dataset in datasets]
    if workers <= 1:
        for task in tasks:
            _build_one(task)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            list(executor.map(_build_one, tasks))
    return out_root


def _build_one(task: tuple[str, str, bool]) -> None:
    family, dataset, force = task
    out_dir = FEATURE_ROOT / FEATURE_VERSION / family
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / f"{dataset}.npz"
    if cache.exists() and not force:
        return

    frame = _dataset_rows(dataset)
    mols = [mol_from_smiles(s) for s in frame["drug"]]
    valid = np.asarray([m is not None for m in mols], dtype=bool)
    fn = family_fn(family)
    x = np.vstack([fn(m) for m in mols]).astype(np.float32, copy=False)
    names = family_feature_names(family)
    groups = tuple(family for _ in names)

    tmp = cache.with_suffix(".npz.tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            x=x,
            feature_names=np.asarray(names, dtype=str),
            source_groups=np.asarray(groups, dtype=str),
            dataset=np.asarray(frame["dataset"], dtype=str),
            source=np.asarray(frame["source"], dtype=str),
            source_row_id=np.asarray(frame["source_row_id"], dtype=np.int64),
            drug=np.asarray(frame["drug"], dtype=str),
            valid_mol=valid,
        )
    tmp.replace(cache)


def _dataset_rows(dataset: str) -> pd.DataFrame:
    d = TDC_ROOT / "admet_group" / dataset
    train_val = pd.read_csv(d / "train_val.csv")
    test = pd.read_csv(d / "test.csv")
    return pd.concat(
        [_rows(train_val, dataset, "train_val"), _rows(test, dataset, "test")],
        ignore_index=True,
    )


def _rows(df: pd.DataFrame, dataset: str, source: str) -> pd.DataFrame:
    col = "Drug" if "Drug" in df.columns else "SMILES"
    return pd.DataFrame(
        {
            "dataset": dataset,
            "source": source,
            "source_row_id": df.index.astype(int),
            "drug": df[col].astype(str),
        }
    )
