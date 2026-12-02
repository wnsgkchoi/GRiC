"""Test the additional graph embedding and score inputs in Table S10.

Build the train-only TDC caches with run_epoch_sweep.py build --only
gcn_ep40,dmpnn_ep100 --seeds 0:5 (40-epoch GCN and 100-epoch D-MPNN). Score loss on
official test molecules whose scaffolds are absent from train and validation. PharmaBench uses epoch-50
banks for seeds 1–2 with the same five --pharmabench directories as
Revision_direction_controls.py: inputs, long_banks, folds, strict_rosters,
outcomes. Output compares native test loss (Brier or MAE); negative gaps
favor the additional input. The scalar-control counts aggregate over both
backbones, whereas the complexity-matched counts retain each backbone.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigvalsh
from scipy.optimize import brentq
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from Revision_direction_controls import scaffold
from Revision_matched import PENALTY, load_cache
from recap.correction.residual import CLIP_EPS
from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.paths import GNN_CACHE_ROOT, RESULTS_ROOT
from recap.preprocess.manual import preprocess_manual


def eigenvalues(x):
    gram = x @ x.T if len(x) < x.shape[1] else x.T @ x
    values = eigvalsh(gram, check_finite=False)
    return values[values > max(values[-1] * 1e-12, 1e-14)]


def fit_direction(train, test, target, alpha):
    w = Ridge(alpha=alpha, fit_intercept=False, solver="cholesky").fit(train, target).coef_
    return train @ w, test @ w


def compare(xf, xt, hf, ht, yf, yt, q, p, binary):
    if binary:
        q, p = np.clip(q, CLIP_EPS, 1 - CLIP_EPS), np.clip(p, CLIP_EPS, 1 - CLIP_EPS)
    q, p = q.astype(float), p.astype(float)
    r = yf - q
    shift = p + r.mean()
    target = r - r.mean()
    xm = xf.mean(axis=0)
    x, t = xf - xm, xt - xm
    df, dt = fit_direction(x, t, target, PENALTY)
    delta = {"manual": dt}

    # Match effective degrees of freedom, then the fitting RMS amplitude.
    ex = eigenvalues(x)
    edf = np.sum(ex / (ex + PENALTY))
    scaler = StandardScaler().fit(hf.astype(float))
    h, z = scaler.transform(hf.astype(float)), scaler.transform(ht.astype(float))
    h_mean = h.mean(axis=0)
    h, z = h - h_mean, z - h_mean
    sx, sh = np.linalg.norm(x), np.linalg.norm(h)
    if min(sx, sh) == 0:
        raise ValueError("The matched input blocks must each contain variation")
    joint = np.column_stack((x / sx, h / sh))
    joint_test = np.column_stack((t / sx, z / sh))
    ej = eigenvalues(joint)
    if not 0 < edf < len(ej):
        raise ValueError("Insufficient joint rank for the prescribed effective degrees of freedom")
    log_alpha = brentq(lambda v: np.sum(ej / (ej + np.exp(v))) - edf,
                       np.log(ej[0]) - 30., np.log(ej[-1]) + 30.)
    jf, jt = fit_direction(joint, joint_test, target, np.exp(log_alpha))
    rms = np.sqrt([np.mean(df**2), np.mean(jf**2)])
    scales = np.divide(rms.min(), rms, out=np.zeros_like(rms), where=rms > 1e-14)
    delta.update(matched_manual=dt * scales[0], matched_joint=jt * scales[1])

    # Penalizing a standardized q coefficient shrinks the net score slope toward one.
    qs = StandardScaler().fit(q[:, None])
    _, delta["offset"] = fit_direction(np.column_stack((x, qs.transform(q[:, None]))),
                                       np.column_stack((t, qs.transform(p[:, None]))), target, PENALTY)

    def loss(direction):
        prediction = shift + direction
        if binary:
            return np.mean((yt - np.clip(prediction, CLIP_EPS, 1 - CLIP_EPS))**2)
        return np.mean(np.abs(yt - prediction))

    return {name: loss(direction) for name, direction in delta.items()}


def tdc(dataset, seed, cache_root):
    split = load_split(dataset, seed)
    y = load_labels(dataset, split)
    fit = split.split.eq("train").to_numpy()
    test = split.split.eq("test").to_numpy()
    groups = split.drug.map(scaffold).to_numpy()
    use = test & ~np.isin(groups, groups[~test])
    binary = metric_and_task(dataset)[1] == "classification"
    x = preprocess_manual(load_features("all", dataset, split)[0], fit).astype(float)
    for arch, cache in (("gcn", "gcn_ep40"), ("dmpnn", "dmpnn_ep100")):
        path = cache_root / cache / f"{dataset}_seed{seed:03d}.npz"
        with np.load(path, allow_pickle=False) as z:
            for key, expected in (("dataset", dataset), ("architecture", arch), ("seed", seed), ("fit_on", "train")):
                if z[key].item() != expected:
                    raise ValueError(f"{path}: unexpected {key}")
        h, q, p = load_cache(path, split, y, fit)
        vals = compare(x[fit], x[use], h[fit], h[use], y[fit].astype(float), y[use].astype(float),
                       q[fit], p[use], binary)
        yield dict(panel="TDC", endpoint=dataset, backbone=arch, seed=seed, n_test=use.sum(),
                   metric="brier" if binary else "mae", **vals)


def pharmabench(dataset, seed, dirs):
    inputs, model, folds, rosters, outcomes = dirs
    with np.load(inputs / f"{dataset}.npz") as z:
        ids, raw, y, roles, binary = z["smiles"], z["x"], z["y"], z["roles"][seed-1], bool(z["binary"].item())
    fit, test = roles == "F", roles == "T"
    with np.load(rosters / f"{dataset}.npz") as z:
        np.testing.assert_array_equal(z["smiles"], ids[test])
        strict = z["strict"].astype(bool)
    truth = pd.read_csv(outcomes / f"{dataset}.csv").set_index("parent").value
    if not truth.index.is_unique:
        raise ValueError(f"Repeated outcome identity in {dataset}")
    yt = truth.loc[ids[test][strict]].to_numpy(float)
    raw = np.where(np.isfinite(raw), raw, np.nan)
    raw[:, ~np.isfinite(raw[fit]).any(axis=0)] = 0
    x = preprocess_manual(raw, fit).astype(float)
    for arch in ("gcn", "dmpnn"):
        name = f"{dataset}__{arch}__{seed}"
        with np.load(folds / f"{name}.npz") as z:
            np.testing.assert_array_equal(z["f"], np.flatnonzero(fit))
            np.testing.assert_array_equal(z["smiles"], ids[fit])
            q = z["fold_p_50"][z["fold"], np.arange(fit.sum())]
        with np.load(model / f"{name}__graph.npz") as z:
            np.testing.assert_array_equal(z["smiles"], ids)
            np.testing.assert_array_equal(z["roles"], roles)
            np.testing.assert_equal(z["seed"].item(), seed)
            np.testing.assert_array_equal(z["f"], np.flatnonzero(fit))
            h, p = z["h_50"], z["p_50"][test][strict]
        vals = compare(x[fit], x[test][strict], h[fit], h[test][strict], y[fit].astype(float), yt, q, p, binary)
        yield dict(panel="PharmaBench", endpoint=dataset, backbone=arch, seed=seed, n_test=len(yt),
                   metric="brier" if binary else "mae", **vals)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-root", type=Path, default=GNN_CACHE_ROOT)
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--seeds", help="START:STOP or a comma-separated list")
    parser.add_argument("--pharmabench", type=Path, nargs=5, metavar=("INPUTS", "MODELS", "FOLDS", "ROSTERS", "OUTCOMES"))
    parser.add_argument("--out", type=Path, default=RESULTS_ROOT / "revision_joint_inputs")
    args = parser.parse_args()
    if args.pharmabench:
        endpoints = (sorted(p.stem for p in args.pharmabench[-1].glob("*.csv"))
                     if args.datasets == "all" else args.datasets.split(","))
        seeds = parse_seeds(args.seeds or "1:3")
        if min(seeds) < 1:
            parser.error("PharmaBench seed IDs start at 1")
        rows = [row for d in endpoints for s in seeds for row in pharmabench(d, s, args.pharmabench)]
    else:
        rows = [row for d in parse_datasets(args.datasets) for s in parse_seeds(args.seeds or "0:5")
                for row in tdc(d, s, args.cache_root)]
    if not rows:
        parser.error("No matching seed/endpoint inputs")
    losses = pd.DataFrame(rows)
    if losses.duplicated(["panel", "endpoint", "backbone", "seed"]).any():
        parser.error("Datasets and seeds must select each fitted model only once")
    args.out.mkdir(parents=True, exist_ok=True)
    losses.to_csv(args.out / "seed_losses.csv", index=False)
    endpoints = ["panel", "metric", "endpoint"]
    joint = losses.groupby(endpoints + ["backbone"])[["matched_joint", "matched_manual"]].mean()
    joint["joint_minus_manual"] = joint.matched_joint - joint.matched_manual
    joint.to_csv(args.out / "matched_complexity.csv")
    offset = losses.groupby(endpoints)[["offset", "manual"]].mean()
    offset["relative_improvement_percent"] = 100 * (1 - offset.offset / offset.manual)
    offset.to_csv(args.out / "score_offset.csv")


if __name__ == "__main__":
    main()
