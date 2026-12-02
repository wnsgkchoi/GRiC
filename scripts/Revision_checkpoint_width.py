#!/usr/bin/env python
"""Summarize the checkpoint and width controls from paired seed results.

Use Revision_checkpoint_fit.py fit and then score to generate the two CSVs
from public TDC data, or supply archived exports with the following schema.
--scores is training_scores.csv with experiment, assay, backbone, budget, task,
metric, seed, mode, width, scope, arm, loss and score. Loss is test Brier score
or MAE, score the endpoint's official metric. The manuscript uses all test rows
and the sum-loss ridge penalty 3000. --contrasts is training_contrasts.csv with
experiment, assay, backbone, budget, task, arm, contrast, effect, low and high.
Its fixed-model paired canonical-molecule intervals use 1,500 bootstrap draws.
These two inputs describe previously fitted models. Output is one row per
condition plus the counts displayed in the checkpoint/width table.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["assay", "backbone", "budget", "task", "metric", "seed"]
CI_KEY = ["assay", "backbone", "budget", "task"]


def compare(scores, intervals, study, ref_mode, ref_width, mode, width, contrast):
    arms = ["base", "concat__sum3000", "residual_is__sum3000"]
    if study == "duration":
        arms.append("residual_oof__sum3000")
    pairs = []
    for checkpoint, hidden in ((ref_mode, ref_width), (mode, width)):
        rows = scores[(scores.experiment == study) & (scores["mode"] == checkpoint)
                      & (scores.width == hidden) & (scores.arm.isin(arms))]
        paired = rows.pivot(index=KEY, columns="arm", values="loss")[arms]
        paired["official"] = rows.loc[rows.arm == "base"].set_index(KEY).score
        if paired.empty or not np.isfinite(paired).all().all():
            raise ValueError(f"Missing scores for {study}/{checkpoint}/{hidden}")
        pairs.append(paired)
    pd.testing.assert_index_equal(pairs[0].index, pairs[1].index)
    ref, alt = (p.groupby(level=KEY[:-1]).mean() for p in pairs)
    result = pd.DataFrame(index=ref.index)
    loss_change = alt.base - ref.base
    result["frozen_loss_change"] = loss_change
    result["lower_frozen_loss"] = loss_change < 0
    sign = np.where(ref.index.get_level_values("metric") == "mae", -1., 1.)
    result["better_official_score"] = (alt.official - ref.official) * sign > 0
    for kind in (["is", "oof"] if study == "duration" else ["is"]):
        arm = f"residual_{kind}__sum3000"
        base_gap = ref[arm] - ref["concat__sum3000"]
        new_gap = alt[arm] - alt["concat__sum3000"]
        result[f"{kind}_win_ref"] = base_gap < 0
        result[f"{kind}_win_alt"] = new_gap < 0
        result[f"{kind}_gap_improved"] = new_gap < base_gap

    ci = intervals[(intervals.experiment == study) & (intervals.arm == "base")
                   & (intervals.contrast == contrast) & intervals.budget.isin(ref.index.get_level_values("budget"))]
    result = result.reset_index().merge(ci[CI_KEY + ["effect", "low", "high"]], on=CI_KEY,
                                       how="left", validate="one_to_one")
    np.testing.assert_allclose(result.frozen_loss_change, result.effect, rtol=1e-5, atol=1e-7)
    if result[["low", "high"]].isna().any().any():
        raise ValueError(f"Missing paired confidence intervals for {contrast}")
    result["lower_loss_interval"] = result.high < 0
    result["n_conditions"] = 1
    return result.assign(experiment=study, checkpoint=mode, width=width)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--contrasts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    all_scores = pd.read_csv(args.scores)
    scores = all_scores.query("scope == 'all'")
    intervals = pd.read_csv(args.contrasts)
    duration = compare(scores, intervals, "duration", "fixed20", 128, "selected", 128,
                       "selected_minus_fixed20")
    widths = []
    for mode in ("fixed20", "selected"):
        for width in (64, 256):
            widths.append(compare(scores, intervals, "width", mode, 128, mode, width,
                                  f"w{width}_minus_w128_{mode}"))
    width = pd.concat(widths)
    keys = ["n_conditions", "lower_frozen_loss", "lower_loss_interval", "better_official_score",
            "is_win_ref", "is_win_alt", "is_gap_improved"]
    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat([duration, width]).to_csv(args.out / "condition_effects.csv", index=False)
    duration.groupby(["budget", "backbone"])[keys + ["oof_win_ref", "oof_win_alt"]].sum().to_csv(
        args.out / "checkpoint_counts.csv")
    width.groupby(["checkpoint", "budget", "width"])[keys].sum().to_csv(args.out / "width_counts.csv")

    # Repeat the same paired win comparisons with the size-scaled penalty
    # and/or after removing canonical test identities seen in fitting data.
    sensitivity = all_scores[all_scores.experiment == "duration"].copy()
    arm_parts = sensitivity.arm.str.split("__", n=1, expand=True)
    sensitivity["readout"], sensitivity["penalty"] = arm_parts[0], arm_parts[1]
    sensitivity = sensitivity[sensitivity.readout.isin(["concat", "residual_is", "residual_oof"])]
    levels = ["scope", "penalty", "mode", *KEY]
    paired = sensitivity.pivot(index=levels, columns="readout", values="loss")
    if not np.isfinite(paired).all().all():
        raise ValueError("Incomplete paired sensitivity readouts")
    avg = paired.groupby(level=levels[:-1]).mean()
    wins = avg[["residual_is", "residual_oof"]].lt(avg.concat, axis=0)
    wins.groupby(level=["scope", "penalty", "mode"]).sum().to_csv(args.out / "sensitivity_wins.csv")
    interaction = intervals.query("experiment == 'width' and budget == 'N100_minus_full' and arm == 'base'")
    interaction.to_csv(args.out / "width_size_interaction.csv", index=False)


if __name__ == "__main__":
    main()
