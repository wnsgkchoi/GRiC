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


def check_cache_rows(cached, split_df, fit_on=None):
    """Verify row order, split membership and (when supplied) the GNN fitting pool."""
    for key in ("source", "source_row_id", "split"):
        if not np.array_equal(cached[key], split_df[key].to_numpy()):
            raise ValueError(f"GNN cache {key} mismatch; use the matching split or rebuild the cache")
    if fit_on is None:
        return
    if fit_on not in ("train", "trainval"):
        raise ValueError("fit_on must be 'train' or 'trainval'")
    if "fit_on" in cached:
        matches = cached["fit_on"].item() == fit_on
    else:
        # Released train-only caches predate fit_on; finite OOF scores mark the fitting rows.
        expected = split_df["split"].isin(("train", "valid") if fit_on == "trainval" else ("train",))
        matches = "oof_pred" in cached and np.array_equal(np.isfinite(cached["oof_pred"]), expected)
    if not matches:
        raise ValueError(f"GNN cache was not fitted on {fit_on!r}; use a distinct --cache-version")


def load_gnn_cache(cache_version: str, dataset: str, seed: int, split_df: pd.DataFrame,
                   *, require_oof: bool = True, fit_on: str | None = None):
    """Load (embedding, optional OOF scores, frozen scores) in split order.

    Historical benchmark callers require OOF scores, while an IS fit uses only
    the frozen scores. Archived caches with both score types support both modes.
    """
    from recap.paths import GNN_CACHE_ROOT

    path = GNN_CACHE_ROOT / cache_version / f"{dataset}_seed{seed:03d}.npz"
    with np.load(path, allow_pickle=False) as cached:
        check_cache_rows(cached, split_df, fit_on)
        h = cached["h"].astype(np.float32, copy=False)
        final_pred = cached["pred"].astype(np.float32, copy=False)
        oof_pred = None
        if require_oof:
            if "oof_pred" not in cached:
                raise ValueError(f"{path.name} has no fold scores; run build_gnn_cache.py with --with-oof")
            oof_pred = cached["oof_pred"].astype(np.float32, copy=False)
    return h, oof_pred, final_pred
