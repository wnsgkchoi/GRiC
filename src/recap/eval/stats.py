"""Endpoint-clustered statistics for paired method comparisons.

The unit of analysis is the ENDPOINT: each contributes (seeds x blocks) paired
runs, summarized by a within-endpoint win rate; uncertainty comes from an
endpoint-clustered percentile bootstrap (resampling the endpoints).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from recap.eval.metrics import aligned


def load_results(results_dir: str | Path) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(Path(results_dir).glob("*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    df["a"] = [aligned(v, m) for v, m in zip(df["value"], df["metric"])]
    return df


def pivot(df: pd.DataFrame, split: str = "test", value: str = "a") -> pd.DataFrame:
    s = df[df["split"] == split]
    return s.pivot_table(index=["dataset", "seed", "block"], columns="variant", values=value)


def endpoint_winrate(pv: pd.DataFrame, method: str, baseline: str) -> pd.Series:
    """Per-endpoint win rate of method over baseline (tie = 0.5)."""
    d = pv[method] - pv[baseline]
    win = (d > 0).astype(float) + 0.5 * (d == 0).astype(float)
    return win.groupby(level="dataset").mean()


def boot_ci(values: np.ndarray, reps: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(values)
    means = values[rng.integers(0, n, size=(reps, n))].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def winrate_summary(pv: pd.DataFrame, method: str, baseline: str) -> dict:
    wr = endpoint_winrate(pv, method, baseline).dropna()
    mean, lo, hi = boot_ci(wr.to_numpy())
    n_win = int((wr > 0.5).sum())
    return {
        "method": method, "baseline": baseline,
        "mean_winrate": mean, "ci_lo": lo, "ci_hi": hi,
        "endpoints_won": n_win, "n_endpoints": int(len(wr)),
    }
