"""Summarize assay-level test scores for Tables S33, S46 and S47."""

from pathlib import Path

import numpy as np
import pandas as pd

ASSAYS = [
    "dili", "hia_hou", "bioavailability_ma", "herg", "cyp3a4_substrate_carbonmangels",
    "cyp2d6_substrate_carbonmangels", "cyp2c9_substrate_carbonmangels", "pgp_broccatelli",
]
SCORES = ["brier_sel_off", "off_sel_off"]
MODELS = [
    "GRiC_Fixed", "Equal_Avg_Fixed", "Concat_Ridge_Fixed", "Stacking_IS_Fixed", "Feat_Ridge_Fixed",
    "GRiC_Tuned", "Concat_Ridge_Tuned", "Stacking_IS_Tuned", "ValW_1D_Tuned", "ValW_2D_Tuned",
    "Feat_Ridge_Tuned", "Fusion_EndToEnd_Tuned", "KRR_Res_IS_Tuned", "LGBM_Res_IS_Tuned",
]


def summarize():
    path = Path(__file__).resolve().parents[1] / "results/validation/criterion_scores.csv"
    scores = pd.read_csv(path)
    assert not scores.duplicated(["dataset", "model", "budget"]).any()
    assert len(scores) == len(ASSAYS) * len(MODELS) * 3
    full = scores[scores.budget == "full"]
    s33 = scores.groupby(["model", "budget"])[SCORES].mean().unstack("budget")
    s33 = s33.swaplevel(axis=1).sort_index(axis=1).loc[MODELS[:1] + MODELS[5:]]
    s47 = full.groupby(["model", "metric"])[SCORES].mean().unstack("metric")
    s47 = s47.loc[MODELS, pd.MultiIndex.from_product([SCORES, ["roc-auc", "pr-auc"]])]

    # The same assay indices are resampled for both rules and both selection criteria.
    sample = np.random.default_rng(2026).integers(0, len(ASSAYS), size=(10000, len(ASSAYS)))
    intervals = {}
    for criterion in SCORES:
        paired = full.pivot(index="dataset", columns="model", values=criterion).loc[ASSAYS]
        for model in MODELS[5:8] + ["ValW_2D_Tuned", "ValW_1D_Tuned"]:
            diff = (paired["GRiC_Fixed"] - paired[model]).to_numpy()
            low, high = np.percentile(diff[sample].mean(axis=1), [2.5, 97.5])
            intervals.setdefault(model, []).extend([diff.mean(), low, high])
    columns = pd.MultiIndex.from_product([SCORES, ["mean", "lower", "upper"]])
    s46 = pd.DataFrame.from_dict(intervals, orient="index", columns=columns)
    return {"S33": s33, "S46": s46, "S47": s47}


if __name__ == "__main__":
    for table, result in summarize().items():
        print(f"Table {table}")
        print(result.to_string(float_format="{:.4f}".format))
