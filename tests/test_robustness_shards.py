from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_robustness
    return run_robustness


def rows(runner):
    return pd.DataFrame([
        dict(dataset="dili", seed=1, split="test", metric="roc-auc", task="classification",
             backbone=bb, variant=variant, value=0.7, residual_source="oof")
        for bb in runner.BACKBONES for variant in ("gnn_only", "recap", "recap_valtuned")
    ])


def test_partial_shard_retries_after_cache_is_available(tmp_path, monkeypatch, runner):
    path = tmp_path / "dili_seed001.csv"
    frame = rows(runner)
    frame.iloc[:3].to_csv(path, index=False)

    def missing(*args, **kwargs):
        raise FileNotFoundError("missing gcn_wide cache")

    monkeypatch.setattr(runner, "run_robustness_one", missing)
    with pytest.raises(FileNotFoundError, match="gcn_wide"):
        runner.score_shard(path, "dili", 1)
    assert not path.exists()
    assert len(pd.read_csv(path.with_suffix(".csv.incomplete"))) == 3
    monkeypatch.setattr(runner, "run_robustness_one", lambda *args, **kwargs: frame)
    runner.score_shard(path, "dili", 1)
    pd.testing.assert_frame_equal(pd.read_csv(path), frame)


def test_complete_legacy_shard_preserved_and_foreign_settings_rejected(tmp_path, monkeypatch, runner):
    path = tmp_path / "dili_seed001.csv"
    frame = rows(runner)
    frame.drop(columns="residual_source").to_csv(path, index=False)
    monkeypatch.setattr(runner, "run_robustness_one", lambda *a, **kw: pytest.fail("Recomputed complete shard"))
    runner.score_shard(path, "dili", 1)
    runner.score_shard(path, "dili", 1)
    pd.testing.assert_frame_equal(pd.read_csv(path), frame)
    frame.loc[0, "residual_source"] = "is"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="choose another"):
        runner.score_shard(path, "dili", 1)
    pd.testing.assert_frame_equal(pd.read_csv(path), frame)
