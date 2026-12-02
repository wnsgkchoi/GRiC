#!/usr/bin/env python
"""Matched-magnitude residual/label directions, OOF feature refits and correction-label budgets.

TDC inputs are the train-only 40-epoch GCN and 100-epoch D-MPNN caches
(gcn_ep40 and dmpnn_ep100, including out-of-fold scores). Each seed has its
own training rows. Both backbones predict the same official test molecules.

PharmaBench family and OOF budget analyses use five study archives:
  INPUTS/DATASET.npz                 molecular features, roles and blinded labels
  MODELS/DATASET__ARCH__SEED__graph.npz  full-fit scores and embeddings (epoch 50)
  FOLDS/DATASET__ARCH__SEED.npz      three scaffold-fold replicas (epoch 50)
  ROSTERS/DATASET.npz                ordered test molecules and the strict mask
  OUTCOMES/DATASET.csv               held-out labels in columns parent,value
ARCH is gcn or dmpnn; SEED is 1 or 2.

Raw assays (CC0), under data/final_datasets/:
https://github.com/mindrank-ai/PharmaBench/tree/16a5258ecbd3917c1eae2dcd739d6534d3041ac3

The study's strict test mask excludes repeated achiral parents and parents or
scaffolds present in the endpoint development set, TDC ADMET or 66 previously
screened molecular rosters. These study-specific masks and GNN banks must be
supplied separately to replay the reported PharmaBench results.
"""

import argparse
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from Revision_correction_diagnostics import CLIP_EPS, budget_fit, load_scores, ridge_weights
from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.eval.metrics import aligned, score_metric
from recap.features.blocks import FAMILIES, family_feature_names
from recap.paths import GNN_CACHE_ROOT, RESULTS_ROOT
from recap.preprocess.manual import preprocess_manual


def scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "INVALID:" + smiles
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or "ACYCLIC:" + Chem.MolToSmiles(mol)


def equal_magnitude(xf, xt, yf, oof, infit, test):
    """Use one signed OOF residual offset and the smallest training RMS."""
    targets = np.column_stack((yf - oof, yf - infit, yf))
    beta, _ = ridge_weights(xf, targets)
    center = xf.mean(axis=0)
    fitting_deltas = (xf - center) @ beta
    test_deltas = (xt - center) @ beta
    rms = np.sqrt(np.mean(fitting_deltas**2, axis=0))
    scales = np.divide(rms.min(), rms, out=np.zeros_like(rms), where=rms > 0)
    anchor = test + targets[:, 0].mean()
    # Columns 1 and 2 correspond to the in-sample residual and label fits.
    return anchor[:, None] + test_deltas[:, 1:] * scales[1:]


def family_losses(xf, xt, yf, yt, oof, test, groups, binary):
    """Refit each subset at the same sum-loss penalty; score per backbone."""
    if set(groups) != set(FAMILIES):
        raise ValueError(f"Expected these feature groups: {FAMILIES}")
    variants = {"full": np.ones(len(groups), dtype=bool)}
    variants.update({f"drop_{family}": groups != family for family in FAMILIES})
    variants["only_ecfp"] = groups == "ecfp"
    for method, columns in variants.items():
        beta, intercept = ridge_weights(xf[:, columns], yf[:, None] - oof)
        pred = test + xt[:, columns] @ beta + intercept
        if binary:
            loss = ((yt[:, None] - np.clip(pred, CLIP_EPS, 1 - CLIP_EPS)) ** 2).mean(axis=0)
        else:
            loss = np.abs(yt[:, None] - pred).mean(axis=0)
        yield method, loss


def point_advantages(y, predictions, binary):
    # A positive difference favors residual fitting. Average the fitted models
    # within each molecule before resampling the common held-out cohort.
    losses = (predictions - y[None, :, None]) ** 2 if binary else abs(predictions - y[None, :, None])
    result = {"bounded_square" if binary else "mae": (losses[:, :, 1] - losses[:, :, 0]).mean(axis=0)}
    if binary:
        nll = -(y[None, :, None] * np.log(predictions) + (1 - y[None, :, None]) * np.log1p(-predictions))
        result["nll"] = (nll[:, :, 1] - nll[:, :, 0]).mean(axis=0)
    return result


def endpoint_intervals(y, groups, predictions, metric, binary, draws):
    predictions = np.asarray(predictions)
    if binary:
        predictions = np.clip(predictions, CLIP_EPS, 1 - CLIP_EPS)
    _, indices = np.unique(groups, return_inverse=True)
    n_groups = 1 + indices.max()
    n = len(y)
    group_counts = np.random.default_rng(20261124).multinomial(
        n_groups, np.full(n_groups, 1 / n_groups), size=draws
    )
    weights = np.vstack((np.ones(n_groups, dtype=int), group_counts))[:, indices]
    advantages = point_advantages(y, predictions, binary)
    effects = {k: (weights @ v) / weights.sum(axis=1) for k, v in advantages.items()}
    if metric != "mae":
        official = []
        for counts in weights:
            rows = np.repeat(np.arange(n), counts)
            truth = y[rows]
            if len(np.unique(truth)) < 2:
                official.append(np.nan)
                continue
            gaps = [
                aligned(score_metric(truth, pred[rows, 0], metric), metric)
                - aligned(score_metric(truth, pred[rows, 1], metric), metric)
                for pred in predictions
            ]
            valid = np.asarray(gaps)[np.isfinite(gaps)]
            official.append(valid.mean() if len(valid) else np.nan)
        effects[f"official_{metric}"] = np.asarray(official)
    else:
        effects["official_mae"] = effects["mae"]
    for name, values in effects.items():
        valid = values[1:][np.isfinite(values[1:])]
        lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
        yield dict(
            metric=name,
            estimate=values[0],
            low=lo,
            high=hi,
            n_models=len(predictions),
            n_scaffolds=n_groups,
            valid_draws=len(valid),
        )


BUDGETS = (32, 64, 128, 256)


def budget_losses(xf, xt, yf, yt, pf, pt, binary, seed):
    """Mean per-molecule loss over eight nested draws and the frozen backbones."""
    if len(yf) < max(BUDGETS):
        raise ValueError("The four-budget comparison requires at least 256 fitting labels")
    rng = np.random.default_rng(np.random.SeedSequence((9851124, seed)))
    losses = np.zeros((len(yt), len(BUDGETS), 3))
    for _ in range(8):
        chain = rng.permutation(len(yf))
        for i, size in enumerate(BUDGETS):
            rows = chain[:size]
            base, remainder, free = budget_fit(xf[rows], xt, yf[rows], pf[rows], pt)
            if not np.isfinite(free).all():
                raise ValueError(f"Free coefficient unidentified at seed {seed}, budget {size}")
            slopes = np.stack((np.ones_like(free), free, 1 + 0.25 * (free - 1)), axis=-1)
            pred = base[:, :, None] + remainder[:, :, None] * slopes
            if binary:
                loss = (np.clip(pred, CLIP_EPS, 1 - CLIP_EPS) - yt[:, None, None]) ** 2
            else:
                loss = abs(pred - yt[:, None, None])
            losses[:, i] += loss.mean(axis=1) / 8
    return losses


def write_budget(cells, draws, out):
    """Paired Poisson scaffold bootstrap shared across endpoints within a panel."""
    groups = pd.Index(np.unique(np.concatenate([scaf for scaf, _ in cells.values()])))
    sums = np.zeros((len(groups), len(cells), len(BUDGETS), 3))
    for e, (scaf, loss) in enumerate(cells.values()):
        np.add.at(sums[:, e], groups.get_indexer(scaf), loss)
    flat = sums.reshape(len(groups), -1)
    rng = np.random.default_rng(20261127)

    def relative(loss):
        denom = loss[..., :1]
        return 100 * np.divide(
            denom - loss[..., 1:], denom, out=np.full_like(loss[..., 1:], np.nan), where=denom > 0
        )

    observed = relative(sums.sum(axis=0))
    sampled = []
    for start in range(0, draws, 100):
        count = min(100, draws - start)
        weights = rng.poisson(1.0, size=(count, len(groups)))
        sampled.append(relative((weights @ flat).reshape(count, *sums.shape[1:])))
    samples = np.concatenate(sampled)
    rows = []
    summaries = [(ep, observed[e], samples[:, e]) for e, ep in enumerate(cells)]
    summaries.append(("endpoint_macro", observed.mean(axis=0), np.nanmean(samples, axis=1)))
    for ep, point, sample in summaries:
        low, high = np.nanquantile(sample, [0.025, 0.975], axis=0)
        for i, budget in enumerate(BUDGETS):
            for j, method in enumerate(("free", "quarter")):
                rows.append(
                    dict(
                        dataset=ep,
                        budget=budget,
                        method=method,
                        reference="fixed1",
                        percent_loss_reduction=point[i, j],
                        low=low[i, j],
                        high=high[i, j],
                    )
                )
    pd.DataFrame(rows).to_csv(out / "oof_budget.csv", index=False)


def tdc(dataset, args):
    metric, task = metric_and_task(dataset)
    binary = task == "classification"
    forecasts, losses, budgets = [], [], []
    ids = None
    for seed in args.seeds:
        split = load_split(dataset, seed)
        fit = split.split.to_numpy() == "train"
        test = split.split.to_numpy() == "test"
        labels = load_labels(dataset, split).astype(float)
        keys = split.loc[test, ["source_row_id", "drug"]].reset_index(drop=True)
        if ids is None:
            ids = keys
            scaf = np.array([scaffold(s) for s in ids.drug])
            yt = labels[test]
        elif not ids.equals(keys) or not np.array_equal(yt, labels[test]):
            raise ValueError(f"Test rows differ across seeds for {dataset}")
        raw, groups, _ = load_features("all", dataset, split)
        x = preprocess_manual(raw, fit).astype(float)
        xf, xt, yf = x[fit], x[test], labels[fit]
        oofs, tests = [], []
        for arch, version in zip(("gcn", "dmpnn"), ("gcn_ep40", "dmpnn_ep100"), strict=True):
            path = args.cache_root / version / f"{dataset}_seed{seed:03d}.npz"
            p, oof = load_scores(
                path, split, labels, "train", seed=seed, dataset=dataset, architecture=arch, need_oof=True
            )
            if binary:
                # Frozen GNNs store float32 probabilities.
                lo, hi = np.float32(CLIP_EPS), np.float32(1 - CLIP_EPS)
                p, oof = np.clip(p, lo, hi), np.clip(oof, lo, hi)
            if args.analysis in ("direction", "both"):
                forecasts.append(equal_magnitude(xf, xt, yf, oof[fit], p[fit], p[test]))
            oofs.append(oof[fit])
            tests.append(p[test])
        if args.analysis == "oof-budget":
            budgets.append(
                budget_losses(xf, xt, yf, yt, np.column_stack(oofs), np.column_stack(tests), binary, seed)
            )
        if args.analysis in ("families", "both"):
            for method, values in family_losses(
                xf, xt, yf, yt, np.column_stack(oofs), np.column_stack(tests), groups, binary
            ):
                losses.extend(
                    dict(
                        dataset=dataset,
                        architecture=a,
                        seed=seed,
                        method=method,
                        metric="brier" if binary else "mae",
                        loss=v,
                    )
                    for a, v in zip(("gcn_ep40", "dmpnn_ep100"), values, strict=True)
                )
    intervals = []
    if forecasts:
        intervals = [
            dict(dataset=dataset, **r)
            for r in endpoint_intervals(yt, scaf, forecasts, metric, binary, args.bootstrap)
        ]
    return losses, intervals, (scaf, np.mean(budgets, axis=0)) if budgets else None


def pharmabench(dirs, datasets, seeds, analysis):
    inputs, models, folds, rosters, outcomes = dirs
    groups = np.repeat(FAMILIES, [len(family_feature_names(name)) for name in FAMILIES])
    records, cells = [], {}
    for dataset in datasets:
        budgets = []
        source = inputs / f"{dataset}.npz"
        with source.open("rb") as handle:
            source_hash = file_digest(handle, "sha256").hexdigest()
        with np.load(source) as z:
            ids, roles, y, raw = (z[k] for k in ("smiles", "roles", "y", "x"))
            fit_scaf = z["scaffold"]
            binary = bool(z["binary"].item())
        if raw.shape != (len(ids), len(groups)) or len(set(ids)) != len(ids):
            raise ValueError(f"{dataset}: input feature shape or molecular identities are inconsistent")
        with np.load(rosters / f"{dataset}.npz") as z:
            roster, keep = z["smiles"], z["strict"]
            if keep.dtype != np.bool_ or not keep.any() or keep.shape != roster.shape:
                raise ValueError(f"{dataset}: expected a nonempty boolean strict-test mask")
            group = z["achiral_scaffold"][keep]
            parents = z["achiral_parent"][keep]
            if len(set(parents)) != len(parents) or np.any(group == ""):
                raise ValueError(f"{dataset}: repeated strict-test parents or missing scaffold groups")
        truth = pd.read_csv(outcomes / f"{dataset}.csv").set_index("parent").value
        if not truth.index.is_unique:
            raise ValueError(f"{dataset}: outcome records contain duplicate parents")
        yt = truth.loc[roster[keep]].to_numpy(float)
        for seed in seeds:
            fit = roles[seed - 1] == "F"
            test = roles[seed - 1] == "T"
            np.testing.assert_array_equal(ids[test], roster)
            if np.isin(fit_scaf[test], fit_scaf[~test]).any():
                raise ValueError(f"{dataset}, seed {seed}: held-out scaffolds overlap development scaffolds")
            if not np.isnan(y[test]).all():
                raise ValueError(f"{dataset}: expected blinded test labels in the feature bank")
            if not np.isfinite(yt).all() or not np.isfinite(y[fit]).all():
                raise ValueError(f"{dataset}: missing fitting or held-out outcome")
            if binary and not set(np.unique(np.r_[yt, y[fit]])).issubset((0, 1)):
                raise ValueError(f"{dataset}: invalid binary label")
            x = np.where(np.isfinite(raw), raw, np.nan)
            x[:, ~np.isfinite(x[fit]).any(axis=0)] = 0
            x = preprocess_manual(x, fit).astype(float)
            oofs, finals = [], []
            common_fold = None
            for arch in ("gcn", "dmpnn"):
                name = f"{dataset}__{arch}__{seed}"
                with np.load(folds / f"{name}.npz") as z:
                    np.testing.assert_array_equal(z["f"], np.flatnonzero(fit))
                    np.testing.assert_array_equal(z["smiles"], ids[fit])
                    np.testing.assert_array_equal(fit_scaf[fit], z["scaffold"])
                    np.testing.assert_equal(str(z["source_sha256"].item()), source_hash)
                    fold = z["fold"]
                    if common_fold is not None:
                        np.testing.assert_array_equal(common_fold, fold)
                    common_fold = fold
                    np.testing.assert_array_equal(np.unique(fold), [0, 1, 2])
                    if len(set(zip(fit_scaf[fit], fold, strict=True))) != len(set(fit_scaf[fit])):
                        raise ValueError(f"{name}: OOF scaffold is assigned to multiple folds")
                    oof = z["fold_p_50"][fold, np.arange(fit.sum())].astype(float)
                with np.load(models / f"{name}__graph.npz") as z:
                    np.testing.assert_equal(z["seed"].item(), seed)
                    np.testing.assert_array_equal(z["f"], np.flatnonzero(fit))
                    np.testing.assert_array_equal(z["roles"], roles[seed - 1])
                    np.testing.assert_array_equal(z["smiles"], ids)
                    pred = z["p_50"][test][keep].astype(float)
                if not np.isfinite(oof).all() or not np.isfinite(pred).all():
                    raise ValueError(f"{name}: nonfinite OOF or test prediction")
                if binary:
                    oof, pred = np.clip(oof, CLIP_EPS, 1 - CLIP_EPS), np.clip(pred, CLIP_EPS, 1 - CLIP_EPS)
                oofs.append(oof)
                finals.append(pred)
            if analysis == "oof-budget":
                budgets.append(
                    budget_losses(
                        x[fit],
                        x[test][keep],
                        y[fit],
                        yt,
                        np.column_stack(oofs),
                        np.column_stack(finals),
                        binary,
                        seed,
                    )
                )
                continue
            for method, losses in family_losses(
                x[fit],
                x[test][keep],
                y[fit],
                yt,
                np.column_stack(oofs),
                np.column_stack(finals),
                groups,
                binary,
            ):
                for arch, loss in zip(("gcn", "dmpnn"), losses, strict=True):
                    records.append(
                        dict(
                            dataset=dataset,
                            architecture=arch,
                            seed=seed,
                            method=method,
                            metric="brier" if binary else "mae",
                            loss=loss,
                        )
                    )
        if budgets:
            cells[dataset] = group, np.mean(budgets, axis=0)
    return records, cells


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default="all")
    p.add_argument("--seeds", help="Half-open START:STOP or comma-separated IDs (TDC: 0:5; PharmaBench: 1:3)")
    p.add_argument(
        "--analysis",
        choices=("direction", "families", "both", "oof-budget"),
        default="both",
        help="both = direction and families; oof-budget = fixed, free and quarter-shrunk slope control",
    )
    p.add_argument("--cache-root", type=Path, help="TDC cache root containing gcn_ep40 and dmpnn_ep100")
    p.add_argument(
        "--pharmabench", type=Path, nargs=5, metavar=("INPUTS", "MODELS", "FOLDS", "ROSTERS", "OUTCOMES")
    )
    p.add_argument("--bootstrap", type=int, help="Default: 400 for direction, 2000 for oof-budget")
    p.add_argument("--out", type=Path, default=RESULTS_ROOT / "revision_direction")
    args = p.parse_args()
    if args.bootstrap is None:
        args.bootstrap = 2000 if args.analysis == "oof-budget" else 400
    if args.bootstrap < 1:
        p.error("--bootstrap must be positive")
    all_losses, intervals, budget_cells = [], [], {}
    seeds = parse_seeds(args.seeds or ("1:3" if args.pharmabench else "0:5"))
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        p.error("Specify distinct, non-negative seed IDs")
    if args.pharmabench:
        if args.analysis not in ("families", "oof-budget") or args.cache_root:
            p.error("--pharmabench uses --analysis families or oof-budget and its own five directories")
        datasets = (
            sorted(f.stem for f in args.pharmabench[4].glob("*.csv"))
            if args.datasets == "all"
            else [n.strip() for n in args.datasets.split(",") if n.strip()]
        )
        if not datasets or len(set(datasets)) != len(datasets):
            p.error("Specify at least one distinct PharmaBench endpoint")
        if not set(seeds).issubset((1, 2)):
            p.error("The PharmaBench experiment uses seeds 1 and 2")
        all_losses, budget_cells = pharmabench(args.pharmabench, datasets, seeds, args.analysis)
    else:
        args.seeds = seeds
        args.cache_root = args.cache_root or GNN_CACHE_ROOT
        datasets = parse_datasets(args.datasets)
        if not datasets or len(set(datasets)) != len(datasets):
            p.error("Specify at least one distinct TDC endpoint")
        for dataset in datasets:
            losses, results, budget = tdc(dataset, args)
            all_losses.extend(losses)
            intervals.extend(results)
            if budget is not None:
                budget_cells[dataset] = budget
    args.out.mkdir(parents=True, exist_ok=True)
    if budget_cells:
        write_budget(budget_cells, args.bootstrap, args.out)
    if intervals:
        pd.DataFrame(intervals).to_csv(args.out / "equal_magnitude_intervals.csv", index=False)
    if all_losses:
        frame = pd.DataFrame(all_losses)
        frame.to_csv(args.out / "family_refits.csv", index=False)
        mean = frame.groupby(["dataset", "metric", "method"]).loss.mean().unstack()
        pct = mean.sub(mean.full, axis=0).div(mean.full, axis=0) * 100
        pct.to_csv(args.out / "family_refit_percent.csv")


if __name__ == "__main__":
    main()
