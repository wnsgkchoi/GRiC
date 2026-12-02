import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from recap.correction import GRiC
from recap.correction.residual import CLIP_EPS
from recap.data.loaders import load_gnn_cache
from recap.experiments import primary
from recap.preprocess.manual import ManualPreprocessor


def test_classification_corrector_uses_clipped_probabilities_and_one_ridge_fit():
    x = np.array([[0.0], [1.0], [1.5], [2.0], [3.0]])
    y = np.array([1, 1, 0, 1, 0])
    base = np.array([0., .15, .75, .9, 1.])
    model = GRiC("classification").fit(x, y, base)
    pre = ManualPreprocessor()
    ridge = Ridge(alpha=3000.).fit(pre.fit_transform(x), y - np.clip(base, CLIP_EPS, 1 - CLIP_EPS))
    fresh = np.array([[1.0], [5.0]])
    new_base = np.array([.20, 1.0])
    expected = np.clip(np.clip(new_base, CLIP_EPS, 1 - CLIP_EPS) + ridge.predict(pre.transform(fresh)),
                       CLIP_EPS, 1 - CLIP_EPS)
    np.testing.assert_allclose(model.predict(fresh, new_base), expected, rtol=1e-6)
    with pytest.raises(ValueError, match="probabilities"):
        model.predict(fresh, [-1.0, 2.0])


def test_primary_uses_frozen_training_errors_by_default(monkeypatch):
    split = pd.DataFrame({"split": ["train", "train", "valid", "test", "test", "test"]})
    y = np.array([2., 2., 2., 12., 14., 15.])
    frozen = np.array([0., 0., 0., 10., 12., 13.])
    oof = np.array([5., 5., 5., np.nan, np.nan, np.nan])
    monkeypatch.setattr(primary, "load_split", lambda *_: split)
    monkeypatch.setattr(primary, "load_labels", lambda *_: y)
    monkeypatch.setattr(primary, "load_features", lambda *_: (np.ones((6, 1)), None, None))
    monkeypatch.setattr(primary, "metric_and_task", lambda *_: ("mae", "regression"))
    requests = []

    def cache(version, dataset, seed, sp, *, require_oof, fit_on):
        requests.append((version, require_oof, fit_on))
        return None, oof if require_oof else None, frozen

    monkeypatch.setattr(primary, "load_gnn_cache", cache)
    actual = primary.score_gric("assay", 1)
    assert actual["n_fit"] == 3 and actual["value"] == 0
    assert primary.score_gric("assay", 1, residual_source="oof")["value"] == 5
    assert requests == [("gcn_tv", False, "trainval"), ("gcn_tv", True, "trainval")]


def test_fold_upgrade_keeps_frozen_model(monkeypatch, tmp_path):
    pytest.importorskip("torch_geometric")
    from dataclasses import replace
    from recap import paths
    from recap.encoders import gnn

    split = pd.DataFrame({"split": ["train"] * 3 + ["valid", "test"],
                          "source": ["train_val"] * 4 + ["test"],
                          "source_row_id": [0, 1, 2, 3, 0],
                          "drug": ["C", "CC", "CCC", "O", "CO"]})
    labels = np.arange(len(split), dtype=np.float32)
    monkeypatch.setattr(gnn, "GNN_CACHE_ROOT", tmp_path)
    monkeypatch.setattr(paths, "GNN_CACHE_ROOT", tmp_path)
    monkeypatch.setattr(gnn, "load_split", lambda *_: split)
    monkeypatch.setattr(gnn, "load_labels", lambda *_: labels)
    monkeypatch.setattr(gnn, "metric_for", lambda *_: "mae")
    fits = []
    monkeypatch.setattr(gnn, "_fit_model", lambda graphs, rows, *_: fits.append(rows.tolist()) or len(rows))
    monkeypatch.setattr(gnn, "_predict", lambda model, graphs, rows, *_: np.full(len(rows), model))
    monkeypatch.setattr(gnn, "_embed", lambda model, graphs, rows, *_: np.full((len(rows), 2), model))
    cfg = gnn.GnnConfig(dataset="assay", cache_version="smoke", fit_on="trainval")
    path = gnn.prepare_gnn_cache(cfg)
    assert fits == [[0, 1, 2, 3]]
    args = ("smoke", "assay", 0, split)
    _, _, initial = load_gnn_cache(*args, require_oof=False, fit_on="trainval")
    with pytest.raises(ValueError, match="--with-oof"):
        load_gnn_cache(*args)
    with pytest.raises(ValueError, match="train"):
        load_gnn_cache(*args, require_oof=False, fit_on="train")
    assert gnn.prepare_gnn_cache(replace(cfg, with_oof=True)) == path
    assert len(fits) == 4
    _, folds, frozen = load_gnn_cache(*args)
    np.testing.assert_array_equal(frozen, initial)
    assert np.isfinite(folds[:4]).all() and np.isnan(folds[4])
    gnn.prepare_gnn_cache(cfg)
    assert len(fits) == 4
    with pytest.raises(ValueError, match="different training order"):
        gnn.prepare_gnn_cache(replace(cfg, archived_training_order=True))
    fits.clear()
    archived = replace(cfg, cache_version="archived", archived_training_order=True)
    gnn.prepare_gnn_cache(archived)
    assert len(fits) == 4 and fits[-1] == [0, 1, 2, 3]
    assert all(len(rows) < 4 for rows in fits[:-1])
