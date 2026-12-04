"""Seal all predictions, then score the ExpansionRx temporal test."""

from collections import defaultdict
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run import (ARCHITECTURES, BUDGETS, ENDPOINTS, IDENTITY, METHODS, POLICIES, RELEASE, SEEDS, TEST_FILE,
                 cell_path, cells, clip, self_test, sha, source_file, transform, verify_done, write_json)

RESAMPLES = 2000
METHOD = {name: i for i, name in enumerate(METHODS)}


def seal_predictions(out, plan, test):
    """Bind the scoring code and complete prediction cohort before opening labels."""
    plan_digest = sha(out / "plan.json")
    seal = {"plan": plan_digest, "score_sha256": sha(Path(__file__)), "cells": {}}
    for endpoint, architecture, seed in cells(plan):
        prediction = cell_path(out, "predictions", endpoint, architecture, seed)
        backbone = cell_path(out, "backbone", endpoint, architecture, seed)
        pred_marker = verify_done(prediction, plan_digest)
        base_marker = verify_done(backbone, plan_digest)
        if (pred_marker["backbone"] != base_marker["sha256"]
                or base_marker["weights"] != sha(backbone.with_suffix(".pt"))):
            raise ValueError(f"Frozen backbone mismatch: {prediction}")
        earlier = pd.read_csv(out / f"{endpoint}_earlier.csv")
        for role in ("fit", "valid"):
            if base_marker[f"{role}_indices"] != np.flatnonzero(earlier.role == role).tolist():
                raise ValueError(f"Base training membership mismatch: {prediction}")
        cases = plan["endpoints"][endpoint]["cases"]
        with np.load(prediction) as bundle, np.load(backbone) as frozen:
            values = bundle["predictions"]
            expected_shape = (len(POLICIES), len(cases), len(METHODS), len(test))
            if values.shape != expected_shape or not np.isfinite(values).all():
                raise ValueError(f"Incomplete predictions: {prediction}")
            if not np.array_equal(bundle["test_id"], test[IDENTITY[0]].to_numpy(dtype=str)):
                raise ValueError(f"Test structures do not align with predictions: {prediction}")
            base = clip(endpoint, frozen["p"][-len(test):])
            if not (values[:, :, METHOD["gnn"], :] == base).all():
                raise ValueError(f"Base changed across budgets or policies: {prediction}")
        for case, choice in zip(cases, pred_marker["choices"], strict=True):
            if (case["budget"], case["draw"], len(case["positions"])) != (choice["budget"], choice["draw"], choice["n"]):
                raise ValueError(f"Incorrect prediction case: {prediction}")
        seal["cells"][prediction.name] = {"prediction": pred_marker["sha256"], "backbone": base_marker["sha256"],
                                          "receipt": sha(prediction.with_suffix(".json"))}
    path = out / "prediction_seal.json"
    if path.exists():
        previous = json.loads(path.read_text())
        previous.pop("locked_utc")
        if previous != seal:
            raise ValueError("The locked predictions or scoring code changed")
    else:
        if (out / "source" / TEST_FILE).exists():
            raise ValueError("Expected to seal predictions before downloading the labeled test")
        write_json(path, dict(seal, locked_utc=datetime.now(timezone.utc).isoformat()))
    print("Locked", len(seal["cells"]), "prediction sets before scoring", flush=True)


def mae_and_resamples(errors, cluster, draws):
    """Reduce errors at each bootstrap draw using shared scaffold multiplicities."""
    counts = np.bincount(cluster, minlength=draws.shape[1])
    flat = errors.reshape(-1, errors.shape[-1])
    sums = np.stack([np.bincount(cluster, row, minlength=len(counts)) for row in flat], axis=1)
    sizes = draws @ counts
    totals = draws @ sums
    boot = np.divide(totals, sizes[:, None], out=np.full_like(totals, np.nan), where=sizes[:, None] > 0)
    return errors.mean(axis=-1), boot.reshape(draws.shape[0], *errors.shape[:-1])


def contrasts(errors):
    """Positive contrasts favor the named method or hypothesis."""
    result = {}
    for budget, row in errors.items():
        gnn, feature, concat, penalized, free, fixed, gric, average = np.moveaxis(row, -1, 0)
        result[budget, "fixed_vs_free"] = free - fixed
        result[budget, "fixed_vs_concat"] = concat - fixed
        result[budget, "free_vs_penalized"] = penalized - free
        result[budget, "free_vs_concat"] = concat - free
        result[budget, "free_retains_80pct"] = (concat - free) - .8 * (concat - fixed)
        result[budget, "gric_vs_concat"] = concat - gric
        result[budget, "gric_vs_avg"] = average - gric
        result[budget, "gric_vs_free"] = free - gric
        result[budget, "gric_vs_gnn"] = gnn - gric
    result["32_minus_full", "fixed_vs_free"] = (result["32", "fixed_vs_free"] - result["full", "fixed_vs_free"])
    return result


def intervals(estimate, samples):
    valid = samples[np.isfinite(samples)]
    lower, upper = np.quantile(valid, [.025, .975]) if len(valid) >= .95 * RESAMPLES else (np.nan, np.nan)
    return {"effect": float(estimate), "lower_95": float(lower), "upper_95": float(upper), "draws": len(valid)}


def summarize(out, plan, test, labels):
    _, cluster = np.unique(test.scaffold, return_inverse=True)
    n_groups = cluster.max() + 1
    draws = np.random.default_rng(1729).multinomial(n_groups, np.full(n_groups, 1. / n_groups), size=RESAMPLES)
    masks = {"primary": test.novel.to_numpy()}
    if not test.novel.all():
        masks["official"] = np.ones(len(test), dtype=bool)
    coverage, cell_scores, scores, effects = [], [], [], []
    pools = defaultdict(list)
    for endpoint, column in ENDPOINTS.items():
        y = transform(endpoint, pd.to_numeric(labels[column], errors="coerce"))
        meta = plan["endpoints"][endpoint]
        cases = meta["cases"]
        budgets = {b: [i for i, c in enumerate(cases) if c["budget"] == b] for b in BUDGETS}
        budgets = {b: inds for b, inds in budgets.items() if inds}
        for subset, novelty in masks.items():
            keep = np.isfinite(y) & novelty
            n, groups = int(keep.sum()), len(np.unique(cluster[keep]))
            eligible = n >= 30 and groups >= 10 and meta["scale"] > 0
            coverage.append({"endpoint": endpoint, "subset": subset, "n_test": n, "test_scaffolds": groups,
                             "n_earlier": meta["learn"] + meta["validate"] + meta["adaptation"],
                             "n_base_fit": meta["learn"], "n_base_valid": meta["validate"],
                             "n_adaptation": meta["adaptation"], "eligible_macro": eligible, "scale": meta["scale"]})
            if n == 0:
                continue
            for architecture in ARCHITECTURES:
                errors = []
                for seed in SEEDS:
                    with np.load(cell_path(out, "predictions", endpoint, architecture, seed)) as prediction:
                        error = np.abs(prediction["predictions"][..., keep] - y[keep])
                    errors.append(error)
                    means = error.mean(axis=-1)
                    for pi, ci, mi in np.ndindex(means.shape):
                        cell_scores.append({"endpoint": endpoint, "subset": subset, "architecture": architecture,
                                            "seed": seed, "policy": POLICIES[pi], "budget": cases[ci]["budget"],
                                            "draw": cases[ci]["draw"], "method": METHODS[mi],
                                            "mae": means[pi, ci, mi], "n_test": n})
                errors = np.stack(errors)
                by_budget = np.stack([errors[:, :, inds].mean(axis=(0, 2)) for inds in budgets.values()], axis=1)
                estimate, samples = mae_and_resamples(by_budget, cluster[keep], draws)
                for pi, policy in enumerate(POLICIES):
                    key = dict(endpoint=endpoint, subset=subset, architecture=architecture, policy=policy)
                    for bi, budget in enumerate(budgets):
                        for mi, method in enumerate(METHODS):
                            mae = estimate[pi, bi, mi]
                            stats = intervals(mae, samples[:, pi, bi, mi])
                            stats["mae"] = stats.pop("effect")
                            scores.append(dict(key, budget=budget, method=method, n_test=n, **stats))
                    point = contrasts({b: estimate[pi, bi] for bi, b in enumerate(budgets)})
                    rep = contrasts({b: samples[:, pi, bi] for bi, b in enumerate(budgets)})
                    for (budget, name), value in point.items():
                        scale = meta["scale"]
                        effects.append(dict(key, budget=budget, contrast=name, n_test=n, scale=scale,
                                            **intervals(value, rep[budget, name])))
                        if eligible:
                            for name_group in (architecture, "both"):
                                pools[subset, name_group, policy, budget, name].append(
                                    (endpoint, value / scale, rep[budget, name] / scale))
        print("Scored", endpoint, flush=True)

    macro = []
    for (subset, architecture, policy, budget, name), rows in sorted(pools.items()):
        value = np.mean([r[1] for r in rows])
        # Endpoints share chemistry. The same bootstrap iteration must enter each mean.
        rep = np.mean([r[2] for r in rows], axis=0)
        macro.append({"subset": subset, "architecture": architecture, "policy": policy, "budget": budget,
                      "contrast": name, "n_assays": len({r[0] for r in rows}), "n_assay_backbones": len(rows),
                      **intervals(value, rep)})
    for name, rows in [("coverage", coverage), ("cell_scores", cell_scores), ("scores", scores),
                       ("effects", effects), ("macro_effects", macro)]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
    return pd.DataFrame(macro)


def judge(macro):
    primary = macro[macro.subset == "primary"].set_index(["policy", "budget", "contrast"]).sort_index()

    def passes(policy, budget, contrast):
        arms = primary.loc[(policy, budget, contrast)].set_index("architecture")
        return bool(arms.loc["both", "lower_95"] > 0 and (arms.loc[list(ARCHITECTURES), "effect"] > 0).all())

    fixed32 = passes("matched", "32", "fixed_vs_free")
    interaction = passes("matched", "32_minus_full", "fixed_vs_free")
    practical = {name: passes("tuned", "32", f"gric_vs_{name}") for name in ("concat", "free", "avg")}
    recover = {b: all(passes("matched", b, c) for c in ("fixed_vs_concat", "free_vs_concat", "free_retains_80pct"))
               for b in ("32", "full")}
    return {"fixed_at_32": fixed32, "larger_fixed_gain_at_32": interaction,
            "fixed_label_budget_hypothesis_supported": fixed32 and interaction,
            "descriptor_gric_tuned_controls": practical,
            "descriptor_gric_recommendation_supported": fixed32 and interaction and all(practical.values()),
            "free_recovers_80pct_of_gain": recover}


def score(out, plan):
    self_test()
    test = pd.read_csv(out / "test_structures.csv")
    seal_predictions(out, plan, test)
    label_path = source_file(out, RELEASE, TEST_FILE)
    labels = pd.read_csv(label_path)
    if len(labels) != len(test) or labels[IDENTITY[0]].duplicated().any():
        raise ValueError("Official labeled test does not match the blinded cohort size")
    labels = labels.set_index(IDENTITY[0]).reindex(test[IDENTITY[0]])
    if not np.array_equal(labels[IDENTITY[1]].to_numpy(), test[IDENTITY[1]].to_numpy()):
        raise ValueError("Official test labels and original blinded structures disagree")
    macro = summarize(out, plan, test, labels)
    evaluation = dict(judge(macro), scored_utc=datetime.now(timezone.utc).isoformat(),
                      label_sha256=sha(label_path), prediction_seal_sha256=sha(out / "prediction_seal.json"),
                      full_official_is_identical_to_primary=bool(test.novel.all()))
    write_json(out / "evaluation.json", evaluation)
    print(json.dumps(evaluation, indent=2), flush=True)
