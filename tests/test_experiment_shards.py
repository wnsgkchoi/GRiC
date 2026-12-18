"""Tests for resumable experiment shard execution and consolidation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


def test_resume_only_with_same_residual_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _experiment_shards import run_shards

    calls: list[tuple[str, int]] = []

    def run(dataset: str, seed: int) -> list[dict[str, object]]:
        calls.append((dataset, seed))
        return [{"dataset": dataset, "seed": seed, "value": 0.6}]

    settings = {"residual_source": "is"}
    run_shards(tmp_path, ["dili"], [1], settings, run)
    run_shards(tmp_path, ["dili"], [1, 2], settings, run)
    assert calls == [("dili", 1), ("dili", 2)]

    with pytest.raises(ValueError, match="settings differ"):
        run_shards(tmp_path, ["dili"], [1], {"residual_source": "oof"}, run)
    assert pd.read_csv(tmp_path / "dili_seed001.csv")["value"].item() == 0.6


def test_consolidate_keeps_residual_source_and_protocol_separate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _experiment_shards import consolidate_shards

    directory = tmp_path / "comparisons"
    directory.mkdir()
    rows = [
        {"dataset": "dili", "seed": 1, "residual_source": source, "protocol": pool, "value": value}
        for source, pool, value in [("is", "train", 0.1), ("is", "trainval", 0.2), ("oof", "trainval", 0.3)]
    ]
    pd.DataFrame(rows).to_csv(directory / "dili_seed001.csv", index=False)
    _, summary_path = consolidate_shards("comparisons", results_root=tmp_path)
    summary = pd.read_csv(summary_path).set_index(["residual_source", "protocol"])
    assert summary["mean"].to_dict() == {("is", "train"): 0.1, ("is", "trainval"): 0.2, ("oof", "trainval"): 0.3}


def test_refit_ranks_use_official_seeds_and_unrounded_means(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from refit_benchmark import summarize_ten_method_ranks

    primary = pd.DataFrame([dict(dataset="one", seed=1, official=0.610421, manual_fixed=0.610153,
                                 metric="roc-auc", task="classification", n_fit=500)])
    names = ["gnn_only", "manual_only", "concat_tuned", "avg", "weighted_ensemble", "stacking_tuned",
             "recap", "recap_valtuned", "cotrain_fh", "cotrain_add", "cotrain_mlf"]
    scores = tmp_path / "scores.csv"
    pd.DataFrame(dict(dataset="one", seed=1, block="all", split="test", protocol="trainval",
                      variant=names, value=0.55)).to_csv(scores, index=False)
    heads = {name: scores for name in ("fh", "add", "mlf")}
    for name in ("fhgnn", "mlfgnn"):
        rows = pd.DataFrame({"dataset": "one", "seed": range(5), name + "_tv_score": 0.7})
        rows.to_csv(tmp_path / f"official_{name}_22_5seeds_tv_refit.csv", index=False)
    summarize_ten_method_ranks(primary, scores, heads, tmp_path, tmp_path)
    ranks = pd.read_csv(tmp_path / "endpoint_ranks.csv", index_col=0)
    assert ranks.shape == (1, 13)
    assert ranks.loc["one", "official_fhgnn"] == ranks.loc["one", "official_mlfgnn"] == 1.5
    assert ranks.loc["one", "is"] == 3
    assert ranks.loc["one", "manual_fixed"] == 4


def test_penalty_terms_use_paired_averages_and_mae_sign(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from reproduce_validation_selection import summarize

    rows = []
    for metric in ("mae", "roc-auc"):
        for method, fixed in (("GRiC", 0.7), ("Concat", 0.6), ("Stack", 0.6), ("Feature", 0.5)):
            for budget in ("16", "32", "full"):
                rows.append(dict(dataset=metric, metric=metric, method=method, budget=budget,
                                 score=0.5, fixed_score=fixed))
    summarize(pd.DataFrame(rows), tmp_path)
    df = pd.read_csv(tmp_path / "terms.csv").query("method == 'Concat'").set_index("metric")
    assert df.loc["roc-auc", "gap"] == pytest.approx(0.2)
    assert df.loc["mae", "I"] == pytest.approx(-20)
    assert df.loc["mae", "II"] == pytest.approx(-20)
    assert df.loc["mae", "gap"] == pytest.approx(-40)
    assert df.loc["mae", "II_lo"] == df.loc["mae", "II_hi"]


def test_figure3_uses_ratio_of_mean_test_losses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from reproduce_validation_selection import figure3_excess_loss

    rows = [
        dict(dataset="half_life_obach", metric="spearman", method="GRiC", budget=budget, loss=loss)
        for budget, losses in (("16", [2, 3]), ("32", [1, 2]), ("full", [1, 3]))
        for loss in losses
    ]
    result = figure3_excess_loss(pd.DataFrame(rows)).set_index("budget")
    assert result.task.eq("regression").all()
    assert result.excess_pct.to_dict() == {"16": 25.0, "32": -25.0}
