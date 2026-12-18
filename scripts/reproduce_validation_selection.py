"""Reproduce validation subsampling and selection of the shared penalty (Figure 3, Tables 2–3, S35–S36, S41 and S44)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

import reproduce_is_ablations_and_hpo as ridge
from recap.correction.residual import apply_additive, residual_target
from recap.data.datasets import ADMET_DATASETS
from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task
from recap.eval.metrics import aligned, score_metric
from recap.paths import RESULTS_ROOT
from recap.preprocess.manual import ManualPreprocessor, preprocess_encoder, preprocess_manual, preprocess_manual_typeaware

METHODS = ("GRiC", "Concat", "Stack")
SHARED = ridge.IDX_3000_8
GRID = ridge.PENALTY_GRID_8


def initial_selection(cache, out):
    """Replay the seed-0 validation search with the original OOF residuals."""
    rows = []
    for dataset in ADMET_DATASETS:
        split = load_split(dataset, 0)
        train = split.split.eq("train").to_numpy()
        val = split.split.eq("valid").to_numpy()
        metric, task = metric_and_task(dataset)
        y = load_labels(dataset, split)
        _, oof, s = load_gnn_cache(cache, dataset, 0, split, fit_on="train")
        if task == "classification":
            oof, s = np.clip(oof, 1e-6, 1 - 1e-6), np.clip(s, 1e-6, 1 - 1e-6)
        residual = residual_target(y[train], oof[train])
        base = aligned(score_metric(y[val], s[val], metric), metric)
        raw, groups, _ = load_features("all", dataset, split)
        variants = {
            "clip": preprocess_manual(raw, train),
            "noclip": ManualPreprocessor(0, 1).fit(raw[train]).transform(raw),
            "typeaware": preprocess_manual_typeaware(raw, groups, train),
        }
        for name, x in variants.items():
            for penalty in (300, 1000, 3000, 10000, 30000):
                correction = Ridge(alpha=penalty).fit(x[train], residual).predict(x)
                pred = apply_additive(s, correction, 1.0, task)
                gain = aligned(score_metric(y[val], pred[val], metric), metric) - base
                rows.append((dataset, metric, name, penalty, gain))
        print(dataset, flush=True)
    df = pd.DataFrame(rows, columns=["dataset", "metric", "preprocessing", "penalty", "validation_gain"])
    df.to_csv(out / "initial_validation.csv", index=False)
    means = df.groupby(["preprocessing", "penalty"]).validation_gain.mean()
    means.unstack().to_csv(out / "initial_means.csv")
    print("Highest mean validation gain (preprocessing, penalty)", means.idxmax())


def validation_samples(dataset, seed, y, binary):
    """Use the same 50 draws for all candidate predictions on a split."""
    yield "full", np.arange(len(y))[None, :]
    for size in ridge.TDC_BUDGETS:
        if size > len(y) or (size > 32 and len(y) < 512):
            continue
        key = 20261207 + 1000 * seed + 37 * size + sum(map(ord, dataset)) % 997
        rng = np.random.default_rng(key)
        yield str(size), np.stack([
            ridge._sample_val_indices_loss(rng, len(y), y, size, binary) for _ in range(ridge.M_DRAWS)
        ])
        if binary and size == 16:
            rng = np.random.default_rng(key)
            yield "unrestricted16", np.stack([
                rng.choice(len(y), size=size, replace=False) for _ in range(ridge.M_DRAWS)
            ])


def evaluate_split(dataset, seed, cache, device, scores, draws, paths, pk, dili):
    metric, task = metric_and_task(dataset)
    binary = task == "classification"
    split = load_split(dataset, seed)
    train, val, test = [split.split.eq(k).to_numpy(copy=True) for k in ("train", "valid", "test")]
    ev = val | test
    y = load_labels(dataset, split).astype(float)
    x = ridge._fast_preprocess_manual_dev(load_features("all", dataset, split)[0], train, device)
    h, _, s = load_gnn_cache(cache, dataset, seed, split, require_oof=False, fit_on="train")
    h = preprocess_encoder(h.astype(float), train).astype(float)
    s = s.astype(float)
    if binary:
        s = ridge._clip_prob(s)
    sd = s[train].std()
    z = (s - s[train].mean()) / (sd if sd >= 1e-8 else 1.0)

    def fit(features, *targets):
        return ridge._fit_ridge_multi_8(features[train], np.column_stack(targets)[train], features[ev], device)

    descriptor, fitted_score = fit(x, y, s).transpose(1, 0, 2)
    models = {
        "GRiC": s[ev, None] + descriptor - fitted_score,
        "Feature": descriptor,
        "Concat": fit(np.column_stack((x, h)), y)[:, 0],
        "Stack": fit(np.column_stack((x, z)), y)[:, 0],
    }
    # S4 jointly selects the blend weight and descriptor penalty, using fixed GRiC as its reference.
    weights = ridge.GAMMA_GRID
    models["ValW"] = np.hstack([s[ev, None] * weights + f[:, None] * (1 - weights) for f in descriptor.T])
    samples = list(validation_samples(dataset, seed, y[val], binary))
    reference = ridge._eval_loss_vec(y[test], models["GRiC"][test[ev]], binary)[SHARED]
    for method, pred in models.items():
        pv, pt = pred[val[ev]], pred[test[ev]]
        losses = (ridge._clip_prob(pv) - y[val, None]) ** 2 if binary else np.abs(pv - y[val, None])
        test_loss = ridge._eval_loss_vec(y[test], pt, binary)
        if method == "ValW":
            tie = SHARED * len(weights) + ridge.IDX_G05
            base = reference
        else:
            tie, base = SHARED, test_loss[SHARED]
            official = ridge._eval_off_vec(y[test], pt, binary, metric)
            valid = ridge._eval_off_vec(y[val], pv, binary, metric)
            for j, lam in enumerate(GRID):
                paths.append((dataset, seed, method, lam, losses[:, j].mean(), valid[j], metric, official[j], test_loss[j]))
        for budget, ids in samples:
            if method == "ValW" and not budget.isdigit():
                continue
            sampled = losses[ids].mean(axis=1)
            choices = [ridge._select_min_idx(row, tie) for row in sampled]
            if dataset == "dili" and seed == 0 and method == "GRiC" and budget in ("16", "32"):
                for draw, j in enumerate(choices):
                    remaining = np.delete(losses, ids[draw], axis=0).mean(axis=0)
                    ranks = [1 + (row < row[j] - 1e-12).sum() for row in (sampled[draw], remaining, test_loss)]
                    dili.append((int(budget), draw, GRID[j], *ranks))
            if method != "ValW":
                scores.append((dataset, seed, metric, method, budget, official[choices].mean(),
                               official[SHARED], test_loss[choices].mean(), base))
            if budget.isdigit():
                for draw, pct in enumerate(100 * (test_loss[choices] / base - 1)):
                    draws.append((dataset, seed, val.sum(), int(budget), draw, method, pct))

    if metric == "spearman":
        floor = max(0.001, np.percentile(y[train], 0.5) / 4)
        for scale in ("raw", "log"):
            target, score = (y, s) if scale == "raw" else (np.log(y.clip(floor)), np.log(s.clip(floor)))
            fitted = score[ev, None] + fit(x, target - score)[:, 0]
            pred = fitted if scale == "raw" else np.exp(fitted)
            criteria = {
                "mae_orig": ridge._eval_loss_vec(y[val], pred[val[ev]], False),
                "mae_fit": ridge._eval_loss_vec(target[val], fitted[val[ev]], False),
                "spearman": -ridge._eval_off_vec(y[val], pred[val[ev]], False, metric),
            }
            rho = ridge._eval_off_vec(y[test], pred[test[ev]], False, metric)
            pk.append((dataset, seed, scale, "fixed", GRID[SHARED], rho[SHARED]))
            for name, loss in criteria.items():
                j = ridge._select_min_idx(loss, SHARED)
                pk.append((dataset, seed, scale, name, GRID[j], rho[j]))


def figure3_excess_loss(split_scores):
    """Compare mean test losses within assays, using full validation as the reference."""
    index = ["dataset", "metric", "method"]
    loss = split_scores[split_scores.method.isin(METHODS)].pivot_table(
        index=index, columns="budget", values="loss"
    )
    excess = 100 * (loss[["16", "32"]].div(loss["full"], axis=0) - 1)
    assays = excess.reset_index().melt(id_vars=index, var_name="budget", value_name="excess_pct")
    assays["task"] = np.where(assays.metric.isin(["mae", "spearman"]), "regression", "classification")
    return assays[["dataset", "task", "method", "budget", "excess_pct"]]


def summarize(split_scores, out):
    """Average within assays before normalizing MAE or resampling paired assays."""
    index = ["dataset", "metric"]
    means = split_scores.pivot_table(index=index, columns=["method", "budget"], values="score")
    df = means.loc[:, means.columns.get_level_values("budget").isin(["full", "16", "32"])].copy()
    for method in (*METHODS, "Feature"):
        fixed = split_scores[split_scores.method == method].groupby(index).fixed_score.mean()
        df[method, "fixed"] = fixed
    df.columns = ["_".join(key) for key in df.columns]
    df.to_csv(out / "assays.csv")
    mae = df.index.get_level_values("metric") == "mae"
    sign = np.where(mae, -1, 1)
    wins = []
    pairs = (("full", "16"), ("full", "32"), ("32", "16"), ("fixed", "16"), ("fixed", "32"), ("fixed", "full"))
    for first, second in pairs:
        for method in METHODS:
            delta = sign * (df[f"{method}_{first}"] - df[f"{method}_{second}"])
            wins.append((method, first, second, (delta > 1e-12).sum(), (delta.abs() <= 1e-12).sum(),
                         (delta < -1e-12).sum()))
    pd.DataFrame(wins, columns="method first second win tie loss".split()).to_csv(out / "wins.csv", index=False)
    df.loc[mae] = 100 * (df.loc[mae].div(df.loc[mae, "Feature_fixed"], axis=0) - 1)
    df.groupby("metric").mean().to_csv(out / "scores.csv")
    terms = []
    groups = {metric: group for metric, group in df.groupby(level="metric")}
    groups["classification"] = df[df.index.get_level_values("metric").isin(["roc-auc", "pr-auc"])]
    for metric, group in groups.items():
        boot = np.random.default_rng(20261217).integers(0, len(group), (10000, len(group)))
        for method in ("Concat", "Stack"):
            shared = group[method + "_fixed"]
            tuned = group[method + "_full"]
            row = dict(metric=metric, method=method, n=len(group))
            for key, diff in (("gap", group.GRiC_fixed - tuned), ("I", shared - tuned), ("II", group.GRiC_fixed - shared)):
                values = diff.to_numpy() * (-1 if metric == "mae" else 1)
                row[key] = values.mean()
                row[key + "_lo"], row[key + "_hi"] = np.quantile(values[boot].mean(1), [0.025, 0.975])
            terms.append(row)
    pd.DataFrame(terms).to_csv(out / "terms.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "validation_selection")
    parser.add_argument("--cache-version", default="gcn")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--initial-selection", action="store_true",
                        help="Run only the initial five-penalty search on seed 0 (requires GCN OOF scores).")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.initial_selection:
        initial_selection(args.cache_version, out)
        return
    scores, draws, paths, pk, dili = [], [], [], [], []
    device = torch.device(args.device)
    for dataset in ADMET_DATASETS:
        for seed in range(5):
            evaluate_split(dataset, seed, args.cache_version, device, scores, draws, paths, pk, dili)
        print(dataset, flush=True)
    splits = pd.DataFrame(scores, columns="dataset seed metric method budget score fixed_score loss fixed_loss".split())
    splits.to_csv(out / "audit_split.csv", index=False)
    pd.DataFrame(dili, columns="budget draw penalty selected_rank remaining_rank test_rank".split()).to_csv(
        out / "figure3_dili.csv", index=False
    )
    figure3_excess_loss(splits).to_csv(out / "figure3_assays.csv", index=False)
    summarize(splits, out)
    pd.DataFrame(pk, columns="dataset seed scale choice lam test_rho".split()).to_csv(out / "pk_scores.csv", index=False)
    d = pd.DataFrame(draws, columns="dataset seed n_val budget draw method pct".split())
    d.to_csv(out / "s4_draws.csv.gz", index=False)
    rows = []
    for group, sub in (("All22", d[d.budget <= 32]), ("Eligible512", d[d.n_val >= 512])):
        for (budget, method), x in sub.groupby(["budget", "method"]):
            rows.append((group, budget, method, x.pct.mean(), x.pct.quantile(0.9), x.groupby("dataset").pct.mean().median()))
    pd.DataFrame(rows, columns="group budget method mean p90 median".split()).to_csv(out / "s4_summary.csv", index=False)
    valid = pd.DataFrame(paths, columns="dataset seed method penalty val_loss val_metric metric test_metric test_loss".split())
    valid.to_csv(out / "all_scores.csv", index=False)
    valid["official"] = np.where(valid.metric == "mae", valid.val_metric, -valid.val_metric)
    lodo = []
    for method, sub in valid.groupby("method"):
        for criterion in ("val_loss", "official"):
            curve = sub.pivot_table(index="dataset", columns="penalty", values=criterion)
            span = curve.max(axis=1) - curve.min(axis=1)
            regret = curve.sub(curve.min(axis=1), axis=0).div(span, axis=0).fillna(0)
            for omit in [None, *curve.index]:
                train = regret if omit is None else regret.drop(omit)
                lodo.append((method, criterion, omit or "none", train.mean().idxmin()))
    pd.DataFrame(lodo, columns="method criterion omit selected".split()).to_csv(out / "lodo.csv", index=False)


if __name__ == "__main__":
    main()
