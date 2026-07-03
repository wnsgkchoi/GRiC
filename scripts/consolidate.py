#!/usr/bin/env python
"""Consolidate raw per-shard result CSVs into the committed paper-ready tables.

Reads ``results/<experiment>/*.csv`` (the resumable raw shards, gitignored) and
writes two tidy tables under the committed ``results/tables/``:

  results/tables/<experiment>.csv          full long table (every metric, every shard)
  results/tables/<experiment>_summary.csv  per (dataset, block, variant, split) mean/std
                                           over seeds for the TDC-primary metric `value`

The summary is the paper-facing artifact (mean +/- std, TDC-leaderboard style); the
full table is the reproducible source of every reported number. Both are committed so
the Zenodo release is self-contained without the heavy raw shards.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from recap.paths import RESULTS_ROOT  # noqa: E402

GROUP_KEYS = ["dataset", "block", "variant", "tier", "mode", "split", "metric", "task"]


def consolidate(experiment: str) -> tuple[Path, Path]:
    shard_dir = RESULTS_ROOT / experiment
    shards = sorted(shard_dir.glob("*.csv"))
    if not shards:
        raise FileNotFoundError(f"No shard CSVs under {shard_dir}")
    df = pd.concat([pd.read_csv(p) for p in shards], ignore_index=True)

    tables_dir = RESULTS_ROOT / "tables"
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
    print(
        f"{experiment}: {len(shards)} shards -> {len(df)} rows "
        f"({df['dataset'].nunique()} datasets, {df['seed'].nunique()} seeds) "
        f"-> {full_path.name}, {summary_path.name}",
        flush=True,
    )
    return full_path, summary_path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("experiments", nargs="+", help="experiment names = results/ subdir names")
    args = p.parse_args()
    for exp in args.experiments:
        consolidate(exp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
