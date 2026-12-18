"""Verify the study summaries without downloading data or importing ML libraries."""

import csv
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read_rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_validation():
    prefix = "results/validation/"
    initial = read_rows(prefix + "initial_validation.csv")
    for scheme in ("clip", "noclip", "typeaware"):
        gains = {}
        for row in initial:
            if row["preprocessing"] == scheme:
                gains.setdefault(float(row["penalty"]), []).append(float(row["validation_gain"]))
        assert len(gains) == 5 and all(len(values) == 22 for values in gains.values())
        assert max(gains, key=lambda p: mean(gains[p])) == 3000
    print("Initial search: all three preprocessing schemes selected 3000.")

    assays = read_rows(prefix + "assays.csv")
    assert len({row["dataset"] for row in assays}) == len(assays) == 22
    for row in read_rows(prefix + "wins.csv"):
        first, second = (row["method"] + "_" + row[k] for k in ("first", "second"))
        margins = [(float(a[first]) - float(a[second])) * (-1 if a["metric"] == "mae" else 1)
                   for a in assays]
        wins = sum(x > 1e-12 for x in margins)
        losses = sum(x < -1e-12 for x in margins)
        counts = wins, len(margins) - wins - losses, losses
        assert counts == tuple(int(row[k]) for k in ("win", "tie", "loss"))
        if row["first"] == "fixed" and row["method"] == "GRiC":
            print(f"Shared GRiC vs tuning with {row['second']} validation: {counts} (wins, ties, losses).")

    for row in read_rows(prefix + "terms.csv"):
        assert isclose(float(row["gap"]), float(row["I"]) + float(row["II"]), abs_tol=1e-12)
    print("Table 3: the penalty and combination terms sum to the observed difference.")


def check_correction():
    splits = read_rows("figures/data/split_alignment.csv")
    assert len(splits) == 250
    for row in splits:
        gain = float(row["mse_gric"]) < float(row["mse_ridge"])
        assert (float(row["alpha_star"]) > 0.5) == gain
    print("Figure 4: the pre-clipping MSE criterion holds on all 250 plotted splits.")

    grover = read_rows("results/grover/TableS25.csv")
    assert len({(r["base"], r["assay"]) for r in grover}) == len(grover) == 12
    wins = sum(float(r["mae_gric_is"]) < min(float(r["mae_native"]), float(r["mae_feat"]))
               for r in grover)
    assert wins == 11
    print(f"Table S25: GRiC reduced MAE below both components in {wins}/12 comparisons.")


if __name__ == "__main__":
    check_validation()
    check_correction()
