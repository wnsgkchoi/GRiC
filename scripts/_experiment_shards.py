"""Shared resumable shard writer and per-experiment CSV consolidation helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recap.paths import RESULTS_ROOT

GROUP_KEYS: tuple[str, ...] = (
    "dataset",
    "block",
    "variant",
    "tier",
    "mode",
    "protocol",
    "residual_source",
    "backbone",
    "split",
    "metric",
    "task",
)


def _verify_or_write_settings(directory: Path, settings: dict[str, Any]) -> None:
    """Ensure all shards in an experiment directory share identical settings."""
    metadata = directory / "settings.json"
    if not metadata.exists():
        if any(directory.glob("*.csv")):
            raise ValueError(f"{directory} contains unlabelled result shards; choose another output name.")
        with tempfile.TemporaryDirectory(dir=directory) as work:
            temp = Path(work) / "settings.json"
            temp.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
            try:
                os.link(temp, metadata)
            except FileExistsError:
                pass
    if json.loads(metadata.read_text()) != settings:
        raise ValueError(f"Experiment settings differ from {metadata}; choose another output name.")


def run_shards(
    directory: Path,
    datasets: Iterable[str],
    seeds: Iterable[int],
    settings: dict[str, Any],
    runner: Callable[[str, int], list[dict[str, Any]] | pd.DataFrame],
) -> None:
    """Execute ``runner(dataset, seed)`` atomically per shard, skipping completed shards."""
    directory.mkdir(parents=True, exist_ok=True)
    _verify_or_write_settings(directory, settings)
    for dataset in datasets:
        for seed in seeds:
            target = directory / f"{dataset}_seed{seed:03d}.csv"
            if target.exists():
                print(f"Reusing {target}", flush=True)
                continue
            frame = pd.DataFrame(runner(dataset, seed))
            with tempfile.TemporaryDirectory(dir=directory) as work:
                temp = Path(work) / target.name
                frame.to_csv(temp, index=False)
                temp.replace(target)
            print(f"Wrote {target}", flush=True)


def consolidate_shards(
    experiment: str,
    results_root: Path | None = None,
) -> tuple[Path, Path]:
    """Concatenate per-seed shard CSVs under ``results/<experiment>`` and write summaries."""
    base_root = results_root if results_root is not None else RESULTS_ROOT
    shard_dir = base_root / experiment
    shards = sorted(shard_dir.glob("*.csv"))
    if not shards:
        raise FileNotFoundError(f"No shard CSVs found under {shard_dir}.")
    df = pd.concat([pd.read_csv(p) for p in shards], ignore_index=True)

    tables_dir = base_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    full_path = tables_dir / f"{experiment}.csv"
    df.to_csv(full_path, index=False)

    keys = [k for k in GROUP_KEYS if k in df.columns]
    summary = (
        df.groupby(keys, dropna=False)["value"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
    )
    summary_path = tables_dir / f"{experiment}_summary.csv"
    summary.to_csv(summary_path, index=False)
    return full_path, summary_path
