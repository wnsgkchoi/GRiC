"""Compare official GRiC scores with the TDC leaderboard recorded on 2026-07-02.

Use the published v1.0.1 snapshot as the reference input. Only its comparator
columns are used. The GRiC values are computed from the run_primary.py shards.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from recap.eval.metrics import LOWER_IS_BETTER
from recap.paths import RESULTS_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path, help="v1.0.1 leaderboard_comparison.csv")
    parser.add_argument("--scores", required=True, type=Path, nargs="+",
                        help="IS and/or OOF primary output directories, or consolidated primary CSVs")
    parser.add_argument("--out", type=Path, default=RESULTS_ROOT / "revision" / "leaderboard.csv")
    args = parser.parse_args()
    paths = [f for p in args.scores for f in (sorted(p.glob("*.csv")) if p.is_dir() else [p])]
    scores = pd.concat((pd.read_csv(f) for f in paths), ignore_index=True)
    if scores.duplicated(["dataset", "seed", "residual_source"]).any():
        raise ValueError("Each endpoint, seed and residual source must have one primary test score")
    if not scores["split"].eq("test").all() or not scores["protocol"].eq("trainval").all():
        raise ValueError("The leaderboard protocol uses official test predictions after a train+valid refit")
    summary = scores.groupby(["dataset", "metric", "residual_source"]).value.agg(
        gric_mean="mean", seed_sd="std", seeds="count"
    ).reset_index()
    reference = pd.read_csv(args.snapshot, usecols=[
        "dataset", "metric", "leaderboard_1_method", "leaderboard_1_score", "lb1_audit", "note"
    ])
    result = summary.merge(reference, on=["dataset", "metric"], how="left", validate="many_to_one")
    if result.leaderboard_1_score.isna().any():
        raise ValueError("A scored endpoint is missing from the leaderboard snapshot")
    sign = np.where(result.metric.isin(LOWER_IS_BETTER), -1, 1)
    result["delta_favoring_gric"] = sign * (result.gric_mean - result.leaderboard_1_score)
    result["snapshot_date"] = "2026-07-02"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
