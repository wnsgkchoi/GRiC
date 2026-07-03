"""Load splits, labels, and manual feature blocks from the in-repo data root.

A split manifest records only membership (split / source / source_row_id / drug).
Labels are read from the local TDC cache and aligned to the manifest by
(source, source_row_id); feature blocks are aligned the same way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from recap.data.datasets import metric_for
from recap.data.splits import SPLIT_VERSION
from recap.paths import FEATURE_ROOT, SPLIT_ROOT, TDC_ROOT

FEATURE_VERSION = "manual_blocks_v1"


def load_split(dataset: str, seed: int) -> pd.DataFrame:
    return pd.read_csv(SPLIT_ROOT / SPLIT_VERSION / f"seed_{seed:03d}" / f"{dataset}.csv")


def load_labels(dataset: str, split_df: pd.DataFrame) -> np.ndarray:
    dataset_dir = TDC_ROOT / "admet_group" / dataset
    train_val = _label_frame(pd.read_csv(dataset_dir / "train_val.csv"), "train_val")
    test = _label_frame(pd.read_csv(dataset_dir / "test.csv"), "test")
    labels = pd.concat([train_val, test], ignore_index=True)
    merged = split_df[["source", "source_row_id"]].merge(
        labels, on=["source", "source_row_id"], how="left", validate="one_to_one"
    )
    if merged["y"].isna().any():
        raise ValueError(f"Missing labels after alignment for {dataset}")
    return merged["y"].to_numpy(dtype=np.float32)


def _label_frame(df: pd.DataFrame, source: str) -> pd.DataFrame:
    return pd.DataFrame(
        {"source": source, "source_row_id": df.index.astype(int), "y": df["Y"].to_numpy()}
    )


def load_features(block: str, dataset: str, split_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble a block by concatenating its feature families, split-aligned."""
    from recap.features.blocks import block_families

    xs, groups, names = [], [], []
    for family in block_families(block):
        x, g, n = _load_family(family, dataset, split_df)
        xs.append(x)
        groups.append(g)
        names.append(n)
    return np.concatenate(xs, axis=1), np.concatenate(groups), np.concatenate(names)


def _load_family(family: str, dataset: str, split_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = FEATURE_ROOT / FEATURE_VERSION / family / f"{dataset}.npz"
    with np.load(path, allow_pickle=False) as cached:
        x = cached["x"].astype(np.float32, copy=False)
        groups = cached["source_groups"].astype(str)
        feature_names = cached["feature_names"].astype(str)
        rows = pd.DataFrame(
            {
                "source": cached["source"].astype(str),
                "source_row_id": cached["source_row_id"].astype(int),
                "cache_idx": np.arange(x.shape[0]),
            }
        )
    merged = split_df[["source", "source_row_id"]].merge(
        rows, on=["source", "source_row_id"], how="left", validate="one_to_one"
    )
    if merged["cache_idx"].isna().any():
        raise ValueError(f"Missing feature rows for family={family}, dataset={dataset}")
    idx = merged["cache_idx"].to_numpy(dtype=int)
    return x[idx], groups, feature_names


def metric_and_task(dataset: str) -> tuple[str, str]:
    from recap.eval.metrics import task_from_metric

    metric = metric_for(dataset)
    return metric, task_from_metric(metric)


def load_gnn_cache(cache_version: str, dataset: str, seed: int, split_df: pd.DataFrame):
    """Return (h, oof_pred, final_pred) from a GNN cache, verified split-aligned."""
    from recap.paths import GNN_CACHE_ROOT

    path = GNN_CACHE_ROOT / cache_version / f"{dataset}_seed{seed:03d}.npz"
    with np.load(path, allow_pickle=False) as cached:
        h = cached["h"].astype(np.float32, copy=False)
        oof_pred = cached["oof_pred"].astype(np.float32, copy=False)
        final_pred = cached["pred"].astype(np.float32, copy=False)
        source = cached["source"].astype(str)
        source_row_id = cached["source_row_id"].astype(int)
    if not np.array_equal(source, split_df["source"].astype(str).to_numpy()):
        raise ValueError(f"GNN cache source order mismatch for {dataset} seed{seed}")
    if not np.array_equal(source_row_id, split_df["source_row_id"].to_numpy(dtype=int)):
        raise ValueError(f"GNN cache source_row_id mismatch for {dataset} seed{seed}")
    return h, oof_pred, final_pred
