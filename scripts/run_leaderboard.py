#!/usr/bin/env python
"""Assemble the committed TDC-leaderboard comparison record results/tables/leaderboard_comparison.csv.

The base per-endpoint GRiC-vs-rank-1 rows are produced by the valtuned experiment
(src/recap/experiments/valtuned.py). This script enriches that record with the training-set size,
the fixed-GRiC seed standard deviation, and the bioavailability_ma display caveat, then rewrites the
committed CSV. The paper table is rendered separately by scripts/paper/build_leaderboard_table.py.

Anchoring policy (decided with fairness in mind): compare GRiC against the LIVE TDC leaderboard #1
per endpoint. The reproducibility audit (Koleiev et al. 2026, `admet2026critical`) is reported only
as a caveat flag on the #1 entry, since the leaky entries are an *easier* (more conservative) bar for
us, not a harder one. bioavailability_ma is special-cased: the live TDC page displays an anomalous
~0.94 AUROC, whereas the MiniMol paper and the leaderboard audit indicate a reproducible AUROC scale
around 0.748.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from recap.paths import RESULTS_ROOT  # noqa: E402

TDIR = RESULTS_ROOT / "tables"            # CSV inputs/output (committed data record)

# bioavailability_ma: live leaderboard rank-1 (accessed 2 July 2026) and the realistic AUROC SOTA.
BIOAV_WEB_SCORE = 0.942          # MiniMol, live TDC leaderboard (accessed 2 July 2026)
BIOAV_WEB_METHOD = "MiniMol"
BIOAV_WEB_CITE = "klaser2024minimol"  # MiniMol has its own source paper
BIOAV_SOURCE_SCORE = 0.748       # realistic AUROC SOTA (MiniMol Tab.2 / audit)


def main():
    df = pd.read_csv(TDIR / "leaderboard_comparison.csv")
    # idempotent: drop columns this script derives, so re-running on its own output is safe
    df = df.drop(columns=[c for c in ["n_train", "lb1_source_score", "recap_fixed_std"] if c in df.columns])
    nt = pd.read_csv(TDIR / "ablation_A_regdecoupling.csv")[["dataset", "n_train"]]
    df = df.merge(nt, on="dataset", how="left")
    recap_std = (
        pd.read_csv(TDIR / "trainval.csv")
        .query("protocol == 'trainval' and split == 'test' and variant == 'recap'")
        .groupby("dataset")["value"].std(ddof=1).rename("recap_fixed_std").reset_index()
    )
    df = df.merge(recap_std, on="dataset", how="left")

    # --- bioavailability_ma: live rank-1 is MiniMol; its displayed AUROC is anomalously high ---
    df["lb1_source_score"] = float("nan")
    b = df.dataset == "bioavailability_ma"
    df.loc[b, "leaderboard_1_method"] = BIOAV_WEB_METHOD
    df.loc[b, "leaderboard_1_score"] = BIOAV_WEB_SCORE
    df.loc[b, "lb1_source_score"] = BIOAV_SOURCE_SCORE
    df.loc[b, "lb1_audit"] = "leakage"          # MiniMol is audit-flagged for data leakage
    df.loc[b, "lb1_cite"] = BIOAV_WEB_CITE
    df.loc[b, "note"] = (f"Live TDC rank-1 {BIOAV_WEB_METHOD} AUROC ~{BIOAV_WEB_SCORE} conflicts with the "
                         f"source-paper/audit AUROC scale (~{BIOAV_SOURCE_SCORE}); this may reflect a "
                         f"metric-display error or an older data version. Gap follows the displayed value.")
    # gap follows the displayed web value (the table mirrors the live leaderboard)
    df.loc[b, "delta_vs_1"] = df.loc[b, "recap_fixed"] - BIOAV_WEB_SCORE

    df = df.sort_values("n_train").reset_index(drop=True)
    out = TDIR / "leaderboard_comparison.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}  ({len(df)} rows)")
    print("status counts:", df.status.value_counts().to_dict())
    print("audit flags among #1:", df.lb1_audit.replace("", "(none)").value_counts().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
