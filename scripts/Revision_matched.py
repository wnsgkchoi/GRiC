#!/usr/bin/env python
"""Matched TDC readouts on fresh frozen GCNs, including in-sample and OOF controls.

With --cache-root DIR, read DIR/DATASET/seed_NNN/gnn_{train,trainval}.npz
instead of training. Archived part*/DATASET shards are also supported. Otherwise
produce those caches under --out. The matched
study used CPU, 20 epochs, seeds 1–5, three OOF folds and a common test set.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recap.baselines.readouts import stacking_input
from recap.correction.residual import CLIP_EPS, apply_additive
from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.eval.metrics import aligned, score_all, score_metric
from recap.paths import RESULTS_ROOT
from recap.preprocess.manual import preprocess_encoder, preprocess_manual

GRID = (30., 100., 300., 1000., 3000., 10000., 30000., 100000.)
PENALTY = 3000.
READOUTS = ("residual_is", "residual", "manual", "concat", "stacking", "stacking_is")


def fresh_gcn(split, y, dataset, seed, task, fit_on, destination):
    """Train folds then the full model using the revision's RNG order on CPU."""
    import torch
    from recap.encoders import gnn

    cfg = gnn.GnnConfig(dataset=dataset, seed=seed, fit_on=fit_on, device="cpu", oof_folds=3)
    graphs = [gnn._mol_to_graph(smiles, target) for smiles, target in zip(split.drug, y)]
    allowed = split.split.isin(["train", "valid"] if fit_on == "trainval" else ["train"])
    fit = np.flatnonzero(allowed)
    all_rows = np.arange(len(y))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        oof = np.full(len(y), np.nan, dtype=np.float32)
        for train, hold in gnn._oof_splits(cfg, split, y, fit, task):
            model = gnn._fit_model(graphs, fit[train], cfg, task)
            oof[fit[hold]] = gnn._predict(model, graphs, fit[hold], cfg, task)
        model = gnn._fit_model(graphs, fit, cfg, task)
        pred = gnn._predict(model, graphs, all_rows, cfg, task)
        h = gnn._embed(model, graphs, all_rows, cfg)
    np.savez_compressed(destination, h=h, oof_pred=oof, pred=pred, y=y,
                        split=split.split.to_numpy(dtype=str), source=split.source.to_numpy(dtype=str),
                        source_row_id=split.source_row_id.to_numpy())
    return h, oof, pred


def cache_path(root, relative):
    """Accept a single experiment directory or its partitioned archive."""
    direct = root / relative
    if direct.is_file():
        return direct
    hits = sorted(root.glob(f"part*/{relative.as_posix()}"))
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise FileNotFoundError(direct)
    raise ValueError(f"Ambiguous archived cache for {relative}: {hits}")


def load_cache(path, split, y, fit):
    with np.load(path, allow_pickle=False) as cache:
        for field in ("source", "source_row_id", "split"):
            if not np.array_equal(cache[field], split[field].to_numpy()):
                raise ValueError(f"{path}: {field} order differs from the requested split")
        if not np.array_equal(cache["y"], y):
            raise ValueError(f"{path}: labels differ from the requested split")
        h, oof, pred = (cache[k] for k in ("h", "oof_pred", "pred"))
    if not np.isfinite(oof[fit]).all() or not np.isnan(oof[~fit]).all():
        raise ValueError(f"{path}: OOF scores must cover exactly the fitting rows")
    if not (np.isfinite(pred).all() and np.isfinite(h).all() and len(h) == len(y) == len(pred)):
        raise ValueError(f"{path}: invalid final GCN scores or embeddings")
    return h, oof, pred


def fit_on_grid(x, y, fit, evaluate, alphas):
    """Centered ridge with unpenalized intercept, primal or dual per fitting size."""
    a = x[fit].astype(np.float64)
    mu = a.mean(axis=0)
    a -= mu
    target = y - y.mean()
    if len(a) < a.shape[1]:
        s, u = np.linalg.eigh(a @ a.T)
        s = np.maximum(s, 0.)
        b = u.T @ target
        w = a.T @ (u @ (b[:, None] / (s[:, None] + alphas)))
    else:
        s, v = np.linalg.eigh(a.T @ a)
        s = np.maximum(s, 0.)
        b = v.T @ (a.T @ target)
        w = v @ (b[:, None] / (s[:, None] + alphas))
    return (x[evaluate].astype(np.float64) - mu) @ w + y.mean()


def readout_predictions(gnn, raw, y, fit, evaluate, task, alphas, operators):
    h, oof, base = gnn
    def bound(p):
        return np.clip(p, CLIP_EPS, 1 - CLIP_EPS) if task == "classification" else p
    oof, base = bound(oof), bound(base)
    m = preprocess_manual(raw, fit)
    hp = preprocess_encoder(h, fit)
    predictions, raw_fixed = {}, {}
    for op in operators:
        if op == "concat":
            x = np.column_stack((hp, m))
        elif op in ("stacking", "stacking_is"):
            x = stacking_input(m, oof if op == "stacking" else base, base, fit)
        else:
            x = m
        target = y[fit].astype(np.float64)
        if op.startswith("residual"):
            target -= (oof if op == "residual" else base)[fit]
        pred = fit_on_grid(x, target, fit, evaluate, alphas)
        if op.startswith("residual"):
            raw_fixed[op] = base[evaluate].astype(float) + pred[:, alphas.index(PENALTY)]
            pred = np.column_stack([apply_additive(base[evaluate], col, 1., task) for col in pred.T])
        else:
            pred = bound(pred)
        predictions[op] = pred
    return predictions, base[evaluate], raw_fixed


def reference_controls(gnn, raw, y, fit, evaluate, task, choices):
    """Match the original sklearn float32 fixed comparators used for paired intervals."""
    h, oof, base = gnn
    def bound(p):
        return np.clip(p, CLIP_EPS, 1 - CLIP_EPS) if task == "classification" else p
    oof, base = bound(oof), bound(base)
    m = preprocess_manual(raw, fit)
    inputs = {"manual": m, "residual": m, "concat": np.column_stack((preprocess_encoder(h, fit), m)),
              "stacking": stacking_input(m, oof, base, fit)}
    output, raw_residual = {}, None
    for op, x in inputs.items():
        target = y[fit].astype(np.float64)
        if op == "residual":
            target -= oof[fit]
        for alpha in {PENALTY, choices[op]}:
            p = Ridge(alpha=alpha).fit(x[fit], target).predict(x[evaluate]).astype(np.float32)
            if op == "residual":
                if alpha == PENALTY:
                    raw_residual = base[evaluate].astype(float) + p
                p = apply_additive(base[evaluate], p, 1., task)
            else:
                p = bound(p)
            if alpha == PENALTY:
                output[op + "_fixed"] = p
            if alpha == choices[op]:
                output[op + "_tuned"] = p
    return output, raw_residual


def experiment(dataset, seed, destination, cache_root):
    split = load_split(dataset, seed)
    y = load_labels(dataset, split)
    metric, task = metric_and_task(dataset)
    raw = load_features("all", dataset, split)[0]
    cell = destination / dataset / f"seed_{seed:03d}"
    cell.mkdir(parents=True, exist_ok=True)
    tr, va, te = (split.split.to_numpy() == k for k in ("train", "valid", "test"))
    tv = tr | va
    def gcn(stage, fit):
        name = f"gnn_{stage}.npz"
        if cache_root is not None:
            path = cache_path(cache_root, Path(dataset) / cell.name / name)
            return load_cache(path, split, y, fit)
        return fresh_gcn(split, y, dataset, seed, task, stage, cell / name)
    validation, _, _ = readout_predictions(gcn("train", tr), raw, y, tr, va, task, GRID, READOUTS)
    final = gcn("trainval", tv)
    test, base, raw_fixed = readout_predictions(final, raw, y, tv, te, task, GRID, READOUTS)
    fixed = {op: test[op][:, GRID.index(PENALTY)] for op in ("residual_is", "stacking_is")}
    fixed["gnn_only"] = base
    curves, metrics, choices = [], [], {}
    for op in READOUTS:
        scores = []
        for j, alpha in enumerate(GRID):
            v = score_metric(y[va].astype(float), validation[op][:, j], metric)
            scores.append(aligned(v, metric))
            curves.append(dict(dataset=dataset, seed=seed, operator=op, alpha=alpha, task=task, metric=metric,
                               n_fit=int(tv.sum()), val_aligned=aligned(v, metric),
                               test_value=score_metric(y[te].astype(float), test[op][:, j], metric)))
        choices[op] = GRID[int(np.nanargmax(scores))]
    reference, raw_oof = reference_controls(final, raw, y, tv, te, task, choices)
    fixed.update(reference)
    for op, pred in fixed.items():
        metrics.append(dict(dataset=dataset, seed=seed, method=op, metric=metric, task=task,
                            official=score_metric(y[te].astype(float), pred, metric), **score_all(y[te], pred, task)))
    fields = {k: split.loc[te, k].to_numpy(dtype=int if k == "source_row_id" else str)
              for k in ("drug", "source_row_id", "source")}
    pd.DataFrame(metrics).to_csv(cell / "metrics.csv", index=False)
    pd.DataFrame(curves).to_csv(cell / "curves.csv", index=False)
    np.savez_compressed(cell / "pairs.npz", **fields, y=y[te], **fixed,
                        raw_residual_is=raw_fixed["residual_is"], raw_residual_fixed=raw_oof)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", default="all")
    p.add_argument("--seeds", default="1:6")
    p.add_argument("--out", type=Path, default=RESULTS_ROOT / "revision_matched")
    p.add_argument("--cache-root", type=Path, help="reuse aligned train and trainval GCN caches")
    args = p.parse_args()
    for ds in parse_datasets(args.datasets):
        for seed in parse_seeds(args.seeds):
            experiment(ds, seed, args.out, args.cache_root)
            print(f"Scored {ds} seed {seed}", flush=True)


if __name__ == "__main__":
    main()
