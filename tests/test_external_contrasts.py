"""The paired MAE contrasts must use the seed weights of the reported scores."""

import csv
from pathlib import Path

import numpy as np


def test_external_chemberta_contrasts_match_five_seed_means():
    path = Path(__file__).resolve().parents[1] / "results/chemberta/TableS17.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 11
    for row in rows:
        for ref in ("chemberta", "feature_only", "gric_oof"):
            expected = float(row[f"mae_{ref}"]) - float(row["mae_gric_is"])
            np.testing.assert_allclose(float(row[f"dmae_vs_{ref}"]), expected, atol=1e-12, rtol=0)
