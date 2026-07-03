"""Deterministic TDC ADMET scaffold-split generation.

For each (dataset, seed) this writes a membership manifest (split / source /
source_row_id / drug) under DATA_ROOT/splits/<version>/seed_XXX/<dataset>.csv.
The TDC held-out test set is fixed; train/valid come from a seeded scaffold split
of the benchmark train_val frame, so the partition is reproducible from the seed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from recap.paths import SPLIT_ROOT, TDC_ROOT

SPLIT_VERSION = "tdc_admet_scaffold_v1"
_FRAC = [0.875, 0.125, 0.0]


def prepare_splits(datasets: Iterable[str], seeds: Iterable[int], force: bool = False) -> Path:
    try:
        from tdc import metadata
        from tdc.benchmark_group import admet_group
        from tdc.utils import create_fold, create_scaffold_split
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyTDC is required for split generation (pip install PyTDC).") from exc

    datasets, seeds = list(datasets), list(seeds)
    TDC_ROOT.mkdir(parents=True, exist_ok=True)
    out_root = SPLIT_ROOT / SPLIT_VERSION
    group = admet_group(path=str(TDC_ROOT))

    for seed in seeds:
        seed_dir = out_root / f"seed_{seed:03d}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        for dataset in datasets:
            out = seed_dir / f"{dataset}.csv"
            if out.exists() and not force:
                continue
            benchmark = group.get(dataset)
            train_val = benchmark["train_val"].copy()
            train_val["source_row_id"] = np.arange(len(train_val), dtype=int)
            test = benchmark["test"].copy()
            test["source_row_id"] = np.arange(len(test), dtype=int)

            method = metadata.admet_splits[dataset]
            if method == "scaffold":
                split = create_scaffold_split(train_val, seed=seed, frac=_FRAC, entity="Drug")
            elif method == "random":
                split = create_fold(train_val, seed=seed, frac=_FRAC)
            else:  # pragma: no cover
                raise NotImplementedError(f"Unsupported ADMET split method: {method}")

            df = pd.concat(
                [
                    _membership(split["train"], "train", "train_val"),
                    _membership(split["valid"], "valid", "train_val"),
                    _membership(test, "test", "test"),
                ],
                ignore_index=True,
            )
            df.insert(0, "dataset", dataset)
            df.insert(1, "seed", seed)
            df.to_csv(out, index=False)
    return out_root


def _membership(df: pd.DataFrame, split: str, source: str) -> pd.DataFrame:
    drug_col = "Drug" if "Drug" in df.columns else "SMILES"
    sid = df["source_row_id"].astype(int) if "source_row_id" in df.columns else df.index.astype(int)
    return pd.DataFrame(
        {
            "split": split,
            "source": source,
            "source_row_id": sid.to_numpy(),
            "drug": df[drug_col].astype(str).to_numpy(),
        }
    )
