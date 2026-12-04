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
