"""Regenerate metrics and paired contrasts from frozen revision predictions."""

from collections import defaultdict
import importlib.util
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from recap.data.datasets import ADMET_DATASETS
from recap.eval.metrics import aligned, score_all, score_metric
from snapshot import E1, EXPANSION, GROVER, PENALTIES, PHASE, read_json


HERE = Path(__file__).resolve().parent
VENDORED = HERE / "engines"


ENGINES = {
    "tdc": (VENDORED / "run_uncertainty.py",),
    "external": (),
    "grover": (
        VENDORED / "grover_reporting.py",
        VENDORED / "e1_reporting.py",
    ),
    "expansionrx": (
        VENDORED / "expansionrx_run.py",
        VENDORED / "expansionrx_score.py",
    ),
    "chemberta": (VENDORED / "run_uncertainty.py",),
}
TDC_IS_METHODS = (
    "residual_is",
    "gnn_only",
    "manual_fixed",
    "equal_avg_fixed",
    "concat_fixed",
    "stacking_fixed",
    "stacking_is",
    "residual_fixed",
)
COUNTS = {
    "tdc": {"gcn": 110, "dmpnn": 110},
    "external": {"b2": 55},
    "grover": {"corrections": 60, "coefficient": 60},
    "expansionrx": {"predictions": 90},
    "chemberta": {"tdc": 110, "external": 55, "temporal": 9, "biogen_published": 30},
}
SEEDS = tuple(range(1, 6))


def load_source(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_arrays(path):
    with np.load(path, allow_pickle=False) as values:
        return dict(values)


def prediction_rows(data):
    return {key.removeprefix("pred__"): val for key, val in data.items() if key.startswith("pred__")}


def five_seeds(rows):
    seeds = sorted((int(a["seed"]), i) for i, a in enumerate(rows))
    if tuple(seed for seed, _ in seeds) != SEEDS:
        raise ValueError("Expected exactly one cell per frozen seed")
    return [rows[i] for _, i in seeds]


def score_tdc(source, out):
    engine = load_source(ENGINES["tdc"][0], "tdc_uncertainty")
    points, interval_rows = [], []
    for backbone in ("gcn", "dmpnn"):
        cohorts = defaultdict(list)
        for path in sorted((source / backbone).glob("*.npz")):
            data = load_arrays(path)
            dataset, seed, task, metric = str(data["dataset"]), int(data["seed"]), str(data["task"]), str(data["metric"])
            y = data["y"].astype(np.float64) if backbone == "gcn" else data["y"]
            subsets = {"all_test": np.ones(len(y), dtype=bool)}
            if backbone == "dmpnn":
                subsets["unseen_canonical"] = data["clean_test"]
            identity = dict(backbone=backbone, dataset=dataset, seed=seed, task=task, metric=metric)
            for scope, mask in subsets.items():
                valid = mask.any() and (task != "classification" or len(np.unique(y[mask])) == 2)
                for variant, pred in prediction_rows(data).items():
                    value = score_metric(y[mask], pred[mask], metric) if valid else np.nan
                    points.append(dict(identity, scope=scope, variant=variant, value=value, n_test=mask.sum()))
            cohorts[dataset].append(data)
        if set(cohorts) != set(ADMET_DATASETS):
            raise ValueError(f"Unexpected TDC cohort for {backbone}")
        for dataset, rows in sorted(cohorts.items()):
            rows = five_seeds(rows)
            if backbone != "gcn":
                continue
            first = rows[0]
            ids = list(zip(first["source"], first["source_row_id"], strict=True))
            table = []
            for data in rows:
                lookup = {key: i for i, key in enumerate(zip(data["source"], data["source_row_id"], strict=True))}
                if len(lookup) != len(ids) or set(ids) != lookup.keys():
                    raise ValueError(f"Frozen test membership differs for {dataset}")
                order = [lookup[key] for key in ids]
                for name in ("drug", "y"):
                    np.testing.assert_array_equal(data[name][order], first[name])
                table.append([data[f"pred__{name}"][order] for name in TDC_IS_METHODS])
            task, metric = str(first["task"]), str(first["metric"])
            y_ref = first["y"].astype(np.float64)
            pred_arr = np.asarray(table, dtype=np.float64)
            direction = -1.0 if metric == "mae" else 1.0

            def eval_seed_scores(indices):
                return np.asarray(
                    [[score_metric(y_ref[indices], p[indices], metric) for p in s] for s in pred_arr],
                    dtype=np.float64,
                )

            point_scores = eval_seed_scores(np.arange(len(y_ref)))
            estimates = direction * (point_scores[:, :1] - point_scores[:, 1:])
            groups, strata, _ = engine.canonical_groups(first["drug"], first["y"], task)
            rng = np.random.default_rng(engine.RNG_SEED)
            draws = np.empty((1000, len(TDC_IS_METHODS) - 1), dtype=np.float64)
            for b_idx in range(1000):
                b_vals = eval_seed_scores(engine.draw_rows(groups, strata, rng))
                draws[b_idx] = direction * (b_vals[:, :1] - b_vals[:, 1:]).mean(axis=0)
            for j, right in enumerate(TDC_IS_METHODS[1:]):
                low, high = np.percentile(draws[:, j], [2.5, 97.5])
                interval_rows.append(dict(dataset=dataset, task=task, metric=metric, left=TDC_IS_METHODS[0],
                                          right=right, paired_mean=estimates[:, j].mean(),
                                          paired_seed_sd=estimates[:, j].std(ddof=1),
                                          ci_lower=low, ci_upper=high,
                                          left_mean=point_scores[:, 0].mean(),
                                          right_mean=point_scores[:, j + 1].mean(),
                                          n_seeds=len(SEEDS), resamples=len(draws)))
    frame = pd.DataFrame(points)
    frame.to_csv(out / "scores.csv", index=False)
    summary = frame.groupby(["backbone", "dataset", "task", "metric", "scope", "variant"])["value"]
    summary.agg(mean="mean", seed_sd="std", n_seeds="count").reset_index().to_csv(
        out / "endpoint_summary.csv", index=False)
    iv_df = pd.DataFrame(interval_rows)
    iv_df.to_csv(out / "gcn_paired_intervals.csv", index=False)
    s3_rows = []
    for ds in ADMET_DATASETS:
        sub = iv_df[iv_df["dataset"] == ds].set_index("right")
        g_m = float(sub.loc["gnn_only", "left_mean"])
        row_s3 = {"dataset": ds, "metric": str(sub.loc["gnn_only", "metric"]), "gric_mean": round(g_m, 3)}
        for r_key, col_lbl in (("gnn_only", "vs_frozen_gcn"), ("manual_fixed", "vs_feature_only"), ("concat_fixed", "vs_concat")):
            r = sub.loc[r_key]
            row_s3[col_lbl] = f"{r['paired_mean']:+.3f} [{r['ci_lower']:+.3f}, {r['ci_upper']:+.3f}]"
        s3_rows.append(row_s3)
    pd.DataFrame(s3_rows).to_csv(out / "table_s3_summary.csv", index=False)


def score_external(source, out):
    records = []
    cohorts = defaultdict(list)
    for path in sorted((source / "b2").glob("*.npz")):
        data = load_arrays(path)
        identity = {key: str(data[key]) for key in ("source", "assay", "assay_id")}
        identity["seed"] = int(data["seed"])
        cohorts[identity["source"], identity["assay_id"]].append(data)
        masks = {"all": np.ones(len(data["y"]), dtype=bool), "exclude_tdc_overlap": ~data["tdc_any_overlap"]}
        for subset, mask in masks.items():
            y = data["y"][mask]
            for variant, pred in prediction_rows(data).items():
                pred = pred[mask]
                values = {"mae": np.abs(y - pred).mean(), "mse": np.square(y - pred).mean(),
                          "spearman": spearmanr(y, pred).statistic}
                for metric, value in values.items():
                    records.append(dict(identity, subset=subset, variant=variant, metric=metric,
                                        value=value, n_test=len(y)))
    if len(cohorts) != 11:
        raise ValueError("Expected eleven external assays")
    for cohort in cohorts.values():
        five_seeds(cohort)
    frame = pd.DataFrame(records)
    frame.to_csv(out / "scores.csv", index=False)
    summary = frame.groupby(["source", "assay", "assay_id", "subset", "variant", "metric"])["value"]
    ep_sum = summary.agg(mean="mean", seed_sd="std", n_seeds="count").reset_index()
    ep_sum.to_csv(out / "endpoint_summary.csv", index=False)
    if "gric_is" in set(ep_sum["variant"]):
        off_mae = ep_sum[(ep_sum["subset"] == "all") & (ep_sum["metric"] == "mae")].pivot_table(
            index=["source", "assay"], columns="variant", values="mean"
        )
        t7_rows = []
        for (src, asy), r in off_mae.iterrows():
            t7_rows.append({
                "source": src,
                "assay": asy,
                "gcn": float(r["graph_d"]),
                "features": float(r["original__manual_direct"]),
                "concat": float(r["original__concat"]),
                "gric_is": float(r["gric_is"]),
                "gric_oof": float(r["original__residual_manual"]),
            })
        t7_df = pd.DataFrame(t7_rows)
        mean_row = {
            "source": "ALL",
            "assay": "Mean across 11 assays",
            **{k: float(t7_df[k].mean()) for k in ("gcn", "features", "concat", "gric_is", "gric_oof")},
        }
        pd.concat([t7_df, pd.DataFrame([mean_row])], ignore_index=True).to_csv(
            out / "table7_summary.csv", index=False
        )


def pick_weight(data, penalty):
    grid = np.array([i / 10 for i in sorted(range(11), key=lambda i: (abs(i - 5), i))])
    native = data["valid__A0__native"]
    feature = data[f"valid__A0__manual_direct__{penalty}"]
    mae = np.abs(grid[:, None] * native + (1 - grid[:, None]) * feature - data["valid_y"]).mean(axis=1)
    selected = np.flatnonzero(mae <= mae.min() + 1e-12)[0]
    return grid[selected], mae[selected]


def grover_contrasts(blocks, engine, kind, pairs=None):
    if set(blocks) != {(b, a) for b in ("grover_fusion", "grover_graph") for a in engine.ASSAYS}:
        raise ValueError(f"Unexpected GROVER assay/input grid for {kind}")
    options = {"pairs": pairs} if pairs is not None else {}
    return pd.concat([engine.paired_contrasts(five_seeds(seeds), kind, *key, **options)
                      for key, seeds in sorted(blocks.items())], ignore_index=True)


def score_grover(source, out):
    engine = load_source(ENGINES["grover"][0], "grover_reporting")
    e1_engine = load_source(ENGINES["grover"][1], "e1_reporting")
    weights, corrections, coefficient = [], [], []
    weighted_blocks, corrections_blocks, coefficient_blocks = (defaultdict(list) for _ in range(3))
    weights_pairs, corrections_pairs = [], []
    for penalty in PENALTIES:
        weights_pairs.extend((f"{method}__{penalty}", f"{control}__{penalty}" if control != "native" else control,
                              penalty) for method, control in (("gric_is", "weighted_avg"), ("weighted_avg", "native"),
                                                                ("gric_is", "native"), ("gric_is", "concat")))
        for anchor in ("A0", "A1"):
            for head, direct in (("manual", "manual_direct"), ("joint", "concat")):
                oo, ins, free = (f"{anchor}__{head}_{kind}__{penalty}" for kind in ("OOF", "IS", "free"))
                corrections_pairs.extend([(oo, ins, "OOF_vs_in_sample_target"),
                                          (oo, f"{anchor}__native", "OOF_vs_final_native"),
                                          (ins, f"{anchor}__native", "in_sample_vs_final_native"),
                                          (free, ins, "free_vs_unit_prediction_coefficient"),
                                          (ins, f"{anchor}__{direct}__{penalty}", "anchored_vs_direct_readout"),
                                          (oo, f"{anchor}__{direct}__{penalty}", "anchored_vs_direct_readout")])
    for path in sorted((source / "corrections").glob("*.npz")):
        data = load_arrays(path)
        identity = {key: str(data[key]) for key in ("base", "assay")}
        identity["seed"] = int(data["seed"])
        key = identity["base"], identity["assay"]
        corrections.extend(engine.score_rows(data, identity))
        corrections_blocks[key].append(data)
        native = data["pred__A0__native"]
        controls = dict(data, pred__native=native)
        controls = {key: value for key, value in controls.items() if not key.startswith(("valid__", "pred__A"))}
        if np.intersect1d(data["valid_indices"], data["test_indices"]).size:
            raise ValueError(f"GROVER validation and test rows overlap: {path.name}")
        for penalty in PENALTIES:
            weight, mae = pick_weight(data, penalty)
            weights.append(dict(identity, penalty=penalty, weight_gnn=weight, n_fit=int(data["n_fit"]),
                                n_valid=len(data["valid_y"]), valid_mae=mae))
            feature = data[f"pred__A0__manual_direct__{penalty}"]
            controls[f"pred__weighted_avg__{penalty}"] = weight * native + (1 - weight) * feature
            controls[f"pred__gric_is__{penalty}"] = data[f"pred__A0__manual_IS__{penalty}"]
            controls[f"pred__concat__{penalty}"] = data[f"pred__A0__concat__{penalty}"]
        weighted_blocks[key].append(controls)
    pd.DataFrame(weights).to_csv(out / "validation_weights.csv", index=False)
    weights_result = grover_contrasts(weighted_blocks, engine, "weighted_avg", weights_pairs)
    weights_result[weights_result["metric"] == "mae"].to_csv(out / "weighted_average_paired_mae.csv", index=False)
    pd.DataFrame(corrections).to_csv(out / "correction_scores.csv", index=False)
    grover_contrasts(corrections_blocks, engine, "corrections", corrections_pairs).to_csv(
        out / "correction_contrasts.csv", index=False)
    for path in sorted((source / "coefficient").glob("*.npz")):
        data = load_arrays(path)
        identity = {key: str(data[key]) for key in ("base", "assay")}
        identity["seed"] = int(data["seed"])
        coefficient.extend(e1_engine.score_rows(data, identity))
        coefficient_blocks[identity["base"], identity["assay"]].append(data)
    grover_contrasts(coefficient_blocks, e1_engine, "e1").to_csv(out / "coefficient_contrasts.csv", index=False)
    pd.DataFrame(coefficient).to_csv(out / "coefficient_scores.csv", index=False)
    terms = pd.read_csv(source / "coefficient_inputs.csv")
    for kind in ("free", "direct"):
        terms[f"{kind}_p_term_sd_over_target"] = (
            terms[f"{kind}_raw_slope"].abs() * terms["p_sd_R"] / terms["target_sd_R"])
    terms["unit_anchor_p_term_sd_over_target"] = terms["p_sd_R"] / terms["target_sd_R"]
    terms.to_csv(out / "coefficient_terms.csv", index=False)
    shutil.copyfile(source / "measured_costs.csv", out / "recorded_training_times.csv")

    first_blk = next(iter(corrections_blocks.values()))[0]
    if "s26_novel_scaffold" in first_blk:
        costs_idx = pd.read_csv(source / "measured_costs.csv").set_index(["base", "assay"])
        s26_rows = []
        for base_k in ("grover_graph", "grover_fusion"):
            for assay_k in engine.ASSAYS:
                seeds_arr = five_seeds(corrections_blocks[base_k, assay_k])
                s0 = seeds_arr[0]
                yt = s0["y"].astype(np.float64)
                canon_t = s0["canonical"]
                dup_m = s0["own_train_overlap"].astype(bool)
                nov_m = s0["s26_novel_scaffold"].astype(bool)
                no_dup_m = ~dup_m
                _, cl_idx = np.unique(canon_t, return_inverse=True)
                n_cl = int(cl_idx.max()) + 1
                cl_sizes = np.bincount(cl_idx)
                draws = np.random.RandomState(20261115).multinomial(n_cl, np.ones(n_cl) / n_cl, size=2000)
                denoms = draws @ cl_sizes

                def _mae_stats(arr_list, msk=None):
                    if msk is None:
                        per_row = np.mean([np.abs(a - yt) for a in arr_list], axis=0)
                        bt = (draws @ np.bincount(cl_idx, weights=per_row, minlength=n_cl)) / denoms
                        return float(per_row.mean()), bt
                    return float(np.mean([np.mean(np.abs(a[msk] - yt[msk])) for a in arr_list])), None

                p_nat = [a["pred__A0__native"].astype(np.float64) for a in seeds_arr]
                p_ft = [a["pred__A0__manual_direct__sum3000"].astype(np.float64) for a in seeds_arr]
                p_eq = [a["s26_equal_avg"].astype(np.float64) for a in seeds_arr]
                p_fg = [a["pred__A0__manual_free__sum3000"].astype(np.float64) for a in seeds_arr]
                p_is = [a["pred__A0__manual_IS__sum3000"].astype(np.float64) for a in seeds_arr]
                p_oof = [a["pred__A0__manual_OOF__sum3000"].astype(np.float64) for a in seeds_arr]
                p_u = [a["s26_fold_unseen"].astype(np.float64) for a in seeds_arr]
                p_s1 = [a["s26_fold_seen1"].astype(np.float64) for a in seeds_arr]
                p_s2 = [a["s26_fold_seen2"].astype(np.float64) for a in seeds_arr]

                m_nat, bt_nat = _mae_stats(p_nat)
                m_ft, _ = _mae_stats(p_ft)
                m_eq, _ = _mae_stats(p_eq)
                m_fg, bt_fg = _mae_stats(p_fg)
                m_is, bt_is = _mae_stats(p_is)
                m_oof, bt_oof = _mae_stats(p_oof)
                m_u, _ = _mae_stats(p_u)
                m_s1, _ = _mae_stats(p_s1)
                m_s2, _ = _mae_stats(p_s2)

                ci_is_nat = np.percentile(100.0 * (bt_is / bt_nat - 1.0), [2.5, 97.5])
                ci_fg_is = np.percentile(100.0 * (bt_fg / bt_is - 1.0), [2.5, 97.5])
                ci_oof_is = np.percentile(100.0 * (bt_oof / bt_is - 1.0), [2.5, 97.5])
                c_row = costs_idx.loc[(base_k, assay_k)]

                s26_rows.append({
                    "base": base_k,
                    "assay": assay_k,
                    "n_fit": int(s0["n_fit"]),
                    "n_test": len(yt),
                    "n_dup": int(dup_m.sum()),
                    "n_novscaf": int(nov_m.sum()),
                    "mae_native": m_nat,
                    "mae_feat": m_ft,
                    "mae_equal_avg": m_eq,
                    "mae_free_gamma": m_fg,
                    "mae_gric_is": m_is,
                    "mae_gric_oof": m_oof,
                    "mae_native_nodup": _mae_stats(p_nat, no_dup_m)[0],
                    "mae_feat_nodup": _mae_stats(p_ft, no_dup_m)[0],
                    "mae_gric_is_nodup": _mae_stats(p_is, no_dup_m)[0],
                    "mae_gric_oof_nodup": _mae_stats(p_oof, no_dup_m)[0],
                    "mae_native_novscaf": _mae_stats(p_nat, nov_m)[0],
                    "mae_feat_novscaf": _mae_stats(p_ft, nov_m)[0],
                    "mae_gric_is_novscaf": _mae_stats(p_is, nov_m)[0],
                    "rel_is_vs_nat_pct": 100.0 * (m_is / m_nat - 1.0),
                    "ci_lo_is_vs_nat_pct": float(ci_is_nat[0]),
                    "ci_hi_is_vs_nat_pct": float(ci_is_nat[1]),
                    "rel_free_vs_is_pct": 100.0 * (m_fg / m_is - 1.0),
                    "ci_lo_free_vs_is_pct": float(ci_fg_is[0]),
                    "ci_hi_free_vs_is_pct": float(ci_fg_is[1]),
                    "rel_oof_vs_is_pct": 100.0 * (m_oof / m_is - 1.0),
                    "ci_lo_oof_vs_is_pct": float(ci_oof_is[0]),
                    "ci_hi_oof_vs_is_pct": float(ci_oof_is[1]),
                    "rel_oof_vs_seen1_pct": 100.0 * (m_u / m_s1 - 1.0),
                    "rel_oof_vs_seen2_pct": 100.0 * (m_u / m_s2 - 1.0),
                    "time_ratio_oof_is": float(c_row["pooled_training_time_ratio"]),
                    "final_min_per_seed": float(c_row["final_minutes_per_seed"]),
                    "gamma_star": float(np.mean([float(a["s26_gamma_star"]) for a in seeds_arr])),
                    "g_free": float(np.mean([float(a["s26_g_free"]) for a in seeds_arr])),
                })
        pd.DataFrame(s26_rows).to_csv(out / "table_s26_grover_summary.csv", index=False)


def _append_s18_feature_contrasts_and_summary(source, out, run, engine, plan, test, labels):
    """Compute paired scaffold-bootstrap GRiC-vs-Feature CIs and Table S18 summary without altering sealed engines."""
    _, cluster = np.unique(test.scaffold, return_inverse=True)
    n_groups = cluster.max() + 1
    draws = np.random.default_rng(1729).multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=engine.RESAMPLES)
    masks = {"primary": test.novel.to_numpy()}
    if not test.novel.all():
        masks["official"] = np.ones(len(test), dtype=bool)
    pools = defaultdict(list)
    extra_effects = []
    idx_feat = engine.METHOD["feature"]
    idx_gric = engine.METHOD["gric"]
    for endpoint, column in run.ENDPOINTS.items():
        y = run.transform(endpoint, pd.to_numeric(labels[column], errors="coerce"))
        meta = plan["endpoints"][endpoint]
        cases = meta["cases"]
        budgets = {b: [i for i, c in enumerate(cases) if c["budget"] == b] for b in run.BUDGETS}
        budgets = {b: inds for b, inds in budgets.items() if inds}
        for subset, novelty in masks.items():
            keep = np.isfinite(y) & novelty
            n, groups = int(keep.sum()), len(np.unique(cluster[keep]))
            eligible = n >= 30 and groups >= 10 and meta["scale"] > 0
            if n == 0:
                continue
            for architecture in run.ARCHITECTURES:
                errors = []
                for seed in run.SEEDS:
                    with np.load(run.cell_path(source, "predictions", endpoint, architecture, seed), allow_pickle=False) as pred:
                        errors.append(np.abs(pred["predictions"][..., keep] - y[keep]))
                errors = np.stack(errors)
                by_budget = np.stack([errors[:, :, inds].mean(axis=(0, 2)) for inds in budgets.values()], axis=1)
                estimate, samples = engine.mae_and_resamples(by_budget, cluster[keep], draws)
                scale = meta["scale"]
                for pi, policy in enumerate(run.POLICIES):
                    for bi, budget in enumerate(budgets):
                        val = estimate[pi, bi, idx_feat] - estimate[pi, bi, idx_gric]
                        rep = samples[:, pi, bi, idx_feat] - samples[:, pi, bi, idx_gric]
                        extra_effects.append(dict(
                            endpoint=endpoint, subset=subset, architecture=architecture,
                            policy=policy, budget=budget, contrast="gric_vs_feature",
                            n_test=n, scale=scale, **engine.intervals(val, rep),
                        ))
                        if eligible:
                            for grp in (architecture, "both"):
                                pools[subset, grp, policy, budget, "gric_vs_feature"].append(
                                    (endpoint, val / scale, rep / scale)
                                )
    extra_macro = []
    for (subset, architecture, policy, budget, name), rows in sorted(pools.items()):
        value = np.mean([r[1] for r in rows])
        rep = np.mean([r[2] for r in rows], axis=0)
        extra_macro.append({
            "subset": subset, "architecture": architecture, "policy": policy, "budget": budget,
            "contrast": name, "n_assays": len({r[0] for r in rows}), "n_assay_backbones": len(rows),
            **engine.intervals(value, rep),
        })
    base_macro = pd.read_csv(out / "macro_effects.csv")
    full_macro = pd.concat([base_macro, pd.DataFrame(extra_macro)], ignore_index=True).sort_values(
        ["subset", "architecture", "policy", "budget", "contrast"], kind="mergesort"
    ).reset_index(drop=True)
    full_macro.to_csv(out / "macro_effects_s18.csv", index=False)

    base_effects = pd.read_csv(out / "effects.csv")
    full_effects = pd.concat([base_effects, pd.DataFrame(extra_effects)], ignore_index=True)
    full_effects.to_csv(out / "effects_s18.csv", index=False)

    coverage_df = pd.read_csv(out / "coverage.csv")
    scores_df = pd.read_csv(out / "scores.csv")
    elig = set(coverage_df[(coverage_df["subset"] == "primary") & (coverage_df["eligible_macro"])]["endpoint"])
    ex_sub = full_macro[(full_macro["subset"] == "primary") & (full_macro["architecture"] == "both")]
    piv = scores_df[(scores_df["subset"] == "primary") & (scores_df["endpoint"].isin(elig))].pivot_table(
        index=["policy", "budget", "endpoint", "architecture"], columns="method", values="mae"
    )

    def fmt_cell(pol, bud, c_name, ml, mr):
        r = ex_sub[(ex_sub["policy"] == pol) & (ex_sub["budget"] == str(bud)) & (ex_sub["contrast"] == c_name)].iloc[0]
        sp = piv.loc[(pol, str(bud))]
        wins = int((sp[ml] < sp[mr] - 1e-12).sum())
        return f"{100*r['effect']:+.2f} [{100*r['lower_95']:+.2f}, {100*r['upper_95']:+.2f}] ({wins}/{len(sp)})"

    s18_rows = []
    for label, pol, c_name, ml, mr in [
        ("Joint [h; m]: gamma=1 vs. free gamma", "matched", "fixed_vs_free", "fixed", "free"),
        ("Joint [h; m]: gamma=1 vs. free gamma", "tuned", "fixed_vs_free", "fixed", "free"),
        ("Joint [h; m]: gamma=1 vs. Concat (gamma=0)", "matched", "fixed_vs_concat", "fixed", "concat"),
        ("Joint [h; m]: gamma=1 vs. Concat (gamma=0)", "tuned", "fixed_vs_concat", "fixed", "concat"),
        ("GRiC vs. bare GNN", "matched", "gric_vs_gnn", "gric", "gnn"),
        ("GRiC vs. bare GNN", "tuned", "gric_vs_gnn", "gric", "gnn"),
        ("GRiC vs. Feature-only", "matched", "gric_vs_feature", "gric", "feature"),
        ("GRiC vs. Feature-only", "tuned", "gric_vs_feature", "gric", "feature"),
        ("GRiC vs. joint free gamma", "matched", "gric_vs_free", "gric", "free"),
        ("GRiC vs. joint free gamma", "tuned", "gric_vs_free", "gric", "free"),
        ("GRiC vs. white-box Concat", "tuned", "gric_vs_concat", "gric", "concat"),
        ("GRiC vs. CV-weighted avg.", "tuned", "gric_vs_avg", "gric", "weighted_avg"),
    ]:
        pol_lbl = "lambda_tilde=3" if pol == "matched" else "CV"
        s18_rows.append({
            "contrast": label,
            "policy": pol_lbl,
            "C_32": fmt_cell(pol, "32", c_name, ml, mr),
            "C_128": fmt_cell(pol, "128", c_name, ml, mr),
            "Full": fmt_cell(pol, "full", c_name, ml, mr),
            "C_32_minus_Full": "",
        })
    for pol, pol_lbl in (("matched", "lambda_tilde=3"), ("tuned", "CV")):
        r_int = ex_sub[(ex_sub["policy"] == pol) & (ex_sub["budget"] == "32_minus_full") & (ex_sub["contrast"] == "fixed_vs_free")].iloc[0]
        e_int = full_effects[
            (full_effects["subset"] == "primary")
            & (full_effects["endpoint"].isin(elig))
            & (full_effects["policy"] == pol)
            & (full_effects["budget"] == "32_minus_full")
            & (full_effects["contrast"] == "fixed_vs_free")
        ]
        w_int = int((e_int["effect"] > 1e-12).sum())
        s18_rows.append({
            "contrast": "Joint [h; m] gain (C=32 minus Full)",
            "policy": pol_lbl,
            "C_32": "",
            "C_128": "",
            "Full": "",
            "C_32_minus_Full": f"{100*r_int['effect']:+.2f} [{100*r_int['lower_95']:+.2f}, {100*r_int['upper_95']:+.2f}] ({w_int}/{len(e_int)})",
        })
    for pol, pol_lbl in (("matched", "lambda_tilde=3"), ("tuned", "CV")):
        cell_map = {}
        for bud, col in (("32", "C_32"), ("128", "C_128"), ("full", "Full")):
            sp = piv.loc[(pol, bud)]
            both = int(((sp["gric"] < sp["gnn"] - 1e-12) & (sp["gric"] < sp["feature"] - 1e-12)).sum())
            cell_map[col] = f"{both}/{len(sp)}"
        s18_rows.append({
            "contrast": "GRiC beats both GNN and Feat",
            "policy": pol_lbl,
            **cell_map,
            "C_32_minus_Full": "",
        })
    pd.DataFrame(s18_rows).to_csv(out / "table_s18_summary.csv", index=False)


def score_expansion(source, out):
    run = load_source(ENGINES["expansionrx"][0], "run")
    engine = load_source(ENGINES["expansionrx"][1], "expansionrx_score")
    plan = read_json(source / "plan.json")
    seal = read_json(source / "prediction_seal.json")
    if (run.sha(source / "plan.json") != seal["plan"]
            or run.sha(ENGINES["expansionrx"][1]) != seal["score_sha256"]
            or run.sha(source / "test_structures.csv") != plan["test_sha256"]):
        raise ValueError("ExpansionRx plan, structures or scoring code differs from the prediction seal")
    test = pd.read_csv(source / "test_structures.csv")
    expected = {}
    for endpoint, backbone, seed in run.cells(plan):
        path = run.cell_path(source, "predictions", endpoint, backbone, seed)
        rows = load_arrays(path)
        np.testing.assert_array_equal(rows["test_id"], test[run.IDENTITY[0]].to_numpy(dtype=str))
        expected[path.name] = run.sha(path)
    if expected != {name: keys["prediction"] for name, keys in seal["cells"].items()}:
        raise ValueError("ExpansionRx predictions differ from the pre-existing seal")
    label_path = source / "source" / run.TEST_FILE
    if run.sha(label_path) != (source / "label_sha256.txt").read_text().strip():
        raise ValueError("ExpansionRx official labels differ from the frozen evaluation")
    labels = pd.read_csv(label_path)
    if len(labels) != len(test) or labels[run.IDENTITY[0]].duplicated().any():
        raise ValueError("ExpansionRx official labels do not match test rows")
    labels = labels.set_index(run.IDENTITY[0]).reindex(test[run.IDENTITY[0]])
    np.testing.assert_array_equal(labels[run.IDENTITY[1]].to_numpy(), test[run.IDENTITY[1]].to_numpy())
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        (scratch / "predictions").symlink_to(source / "predictions", target_is_directory=True)
        engine.summarize(scratch, plan, test, labels)
        for path in scratch.glob("*.csv"):
            shutil.move(path, out / path.name)
    _append_s18_feature_contrasts_and_summary(source, out, run, engine, plan, test, labels)


def _cluster_mae_ci(canon, y_true, pred_a, pred_b, n_boot=1000, seed=42):
    df = pd.DataFrame({"c": canon, "ea": np.abs(y_true - pred_a), "eb": np.abs(y_true - pred_b)})
    g = df.groupby("c", sort=False).agg(ea=("ea", "sum"), eb=("eb", "sum"), n=("ea", "size"))
    ea_c, eb_c, n_c = g["ea"].to_numpy(), g["eb"].to_numpy(), g["n"].to_numpy()
    pt = float((eb_c.sum() - ea_c.sum()) / n_c.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n_c), size=(n_boot, len(n_c)))
    diffs = (eb_c[idx].sum(axis=1) - ea_c[idx].sum(axis=1)) / n_c[idx].sum(axis=1)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return pt, float(lo), float(hi)


def score_chemberta(source, out):
    engine = load_source(ENGINES["chemberta"][0], "tdc_uncertainty")
    # 1. 22 TDC endpoints (Tables 8, S19)
    tdc_methods = (
        "chemberta", "feature_only", "equal_avg", "concat", "gric_is",
        "free_gamma_is", "clipped_gamma_is", "shrink_gamma_is", "shrink3000_gamma_is", "logit_or_gric_is",
    )
    cohorts = defaultdict(list)
    seed_rows, iv_rows, liv_rows = [], [], []
    for path in sorted((source / "tdc").glob("*.npz")):
        cohorts[str(load_arrays(path)["dataset"])].append(load_arrays(path))
    if set(cohorts) != set(ADMET_DATASETS):
        raise ValueError("Unexpected TDC ChemBERTa cohort")
    for dataset, rows in sorted(cohorts.items()):
        rows = five_seeds(rows)
        first = rows[0]
        task, metric = str(first["task"]), str(first["metric"])
        ids = list(zip(first["source"], first["source_row_id"], strict=True))
        seed_preds = []
        for data in rows:
            lookup = {k: i for i, k in enumerate(zip(data["source"], data["source_row_id"], strict=True))}
            order = [lookup[k] for k in ids]
            y_te = data["y"][order].astype(np.float64)
            np.testing.assert_array_equal(y_te, first["y"].astype(np.float64))
            pmap = {m: data[f"pred__{m}"][order].astype(np.float64) for m in tdc_methods}
            seed_preds.append(pmap)
            for m in tdc_methods:
                seed_rows.append({
                    "dataset": dataset, "seed": int(data["seed"]), "task": task, "metric": metric,
                    "n_fit": int(data["n_fit"]), "n_test": len(y_te), "method": m,
                    "official": float(score_metric(y_te, pmap[m], metric)),
                    **score_all(y_te, pmap[m], task),
                    "g_free": float(data["g_free"]), "g_clip": float(data["g_clip"]),
                    "g_sh30": float(data["g_sh30"]), "g_sh3000": float(data["g_sh3000"]),
                    "gamma_star": float(data["gamma_star"]),
                    "rms_is": float(data["rms_is"]), "norm_c_is": float(data["norm_c_is"]),
                })
        y_ref = first["y"].astype(np.float64)
        groups, strata, _ = engine.canonical_groups(first["drug"], y_ref, task)

        for left_m, target_list, comps in (
            ("gric_is", iv_rows, [m for m in tdc_methods[:9] if m != "gric_is"]),
            ("logit_or_gric_is", liv_rows, [m for m in ("chemberta", "feature_only", "equal_avg", "concat", "gric_is")]),
        ):
            if left_m == "logit_or_gric_is" and task != "classification":
                continue
            stacked = [np.stack([sp[left_m], *(sp[m] for m in comps)]) for sp in seed_preds]

            def eval_d(idx):
                pts = np.array([[score_metric(y_ref[idx], p[idx], metric) for p in s] for s in stacked])
                return pts, aligned(pts[:, :1] - pts[:, 1:], metric)

            pts_f, diff_f = eval_d(np.arange(len(y_ref)))
            rng = np.random.default_rng(engine.RNG_SEED)
            boot = np.empty((1000, len(comps)), dtype=np.float64)
            for b_i in range(1000):
                boot[b_i] = eval_d(engine.draw_rows(groups, strata, rng))[1].mean(axis=0)
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            for j, rm in enumerate(comps):
                target_list.append({
                    "dataset": dataset, "task": task, "metric": metric, "left": left_m, "right": rm,
                    "paired_mean": float(diff_f[:, j].mean()), "paired_seed_sd": float(diff_f[:, j].std(ddof=1)),
                    "ci_lower": float(lo[j]), "ci_upper": float(hi[j]),
                    "left_mean": float(pts_f[:, 0].mean()), "right_mean": float(pts_f[:, j + 1].mean()),
                })

    pd.DataFrame(seed_rows).to_csv(out / "tdc_chemberta_seeds.csv", index=False)
    pd.DataFrame(iv_rows).to_csv(out / "table_s19_tdc_chemberta_intervals.csv", index=False)
    pd.DataFrame(liv_rows).to_csv(out / "tdc_chemberta_logit_intervals.csv", index=False)

    # 2. 11 External Biogen/ASAP assays (Tables S14, S25)
    ext_methods = (
        "chemberta", "feature_only", "equal_avg", "concat", "gric_is",
        "free_gamma_is", "clipped_gamma_is", "shrink_gamma_is", "gric_oof",
    )
    ext_rows, ext_pooled = [], {}
    ext_cohorts = defaultdict(list)
    for path in sorted((source / "external").glob("*.npz")):
        d = load_arrays(path)
        src_k, aid_k, lbl_k, seed_k = str(d["source"]), str(d["assay_id"]), str(d["assay"]), int(d["seed"])
        ext_cohorts[src_k, aid_k].append(d)
        y_all_t = d["y"].astype(np.float64)
        strict_m = ~d["tdc_overlap_test"].astype(bool)
        for subset, keep in (("official", np.ones(len(y_all_t), dtype=bool)), ("exclude_tdc_matches", strict_m)):
            yt = y_all_t[keep]
            for m in ext_methods:
                yp = d[f"pred__{m}"].astype(np.float64)[keep]
                ext_rows.append({
                    "subset": subset, "source": src_k, "assay_id": aid_k, "assay": lbl_k, "seed": seed_k,
                    "n_fit": int(d["n_fit"]), "n_test": int(keep.sum()), "method": m,
                    "mae": float(np.mean(np.abs(yt - yp))),
                    "rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
                    "spearman": float(spearmanr(yt, yp).statistic),
                    "g_free": float(d["g_free"]), "gamma_star": float(d["gamma_star"]),
                    "rms_is": float(d["rms_is"]), "rms_oof": float(d["rms_oof"]),
                    "rms_ratio": float(d["rms_is"]) / (float(d["rms_oof"]) + 1e-12),
                    "norm_c_is": float(d["norm_c_is"]), "norm_c_oof": float(d["norm_c_oof"]),
                    "norm_c_ratio": float(d["norm_c_is"]) / (float(d["norm_c_oof"]) + 1e-12),
                })
        pk = (src_k, aid_k, lbl_k)
        if pk not in ext_pooled:
            ext_pooled[pk] = {"seeds": []}
        ext_pooled[pk]["seeds"].append(d)
    if len(ext_cohorts) != 11:
        raise ValueError("Expected 11 external ChemBERTa assays")
    ext_df = pd.DataFrame(ext_rows)
    ext_df.to_csv(out / "ext_chemberta_seeds.csv", index=False)

    ci_rows = []
    for (src_k, aid_k, lbl_k), info in sorted(ext_pooled.items()):
        ordered_seeds = five_seeds(info["seeds"])
        canons = [c for s in ordered_seeds for c in s["canon_test"].tolist()]
        yt = np.concatenate([s["y"].astype(np.float64) for s in ordered_seeds])
        p_is = np.concatenate([s["pred__gric_is"].astype(np.float64) for s in ordered_seeds])
        sub = ext_df[(ext_df["subset"] == "official") & (ext_df["assay"] == lbl_k)]
        rec = {
            "source": src_k, "assay_id": aid_k, "assay": lbl_k,
            "n_fit": float(sub["n_fit"].mean()), "n_test": float(sub["n_test"].mean()),
            "rms_ratio": float(sub[sub["method"] == "gric_is"]["rms_ratio"].mean()),
            "norm_c_ratio": float(sub[sub["method"] == "gric_is"]["norm_c_ratio"].mean()),
            "gamma_star": float(sub[sub["method"] == "gric_is"]["gamma_star"].mean()),
        }
        for m in ext_methods:
            rec[f"mae_{m}"] = float(sub[sub["method"] == m]["mae"].mean())
            rec[f"rmse_{m}"] = float(sub[sub["method"] == m]["rmse"].mean())
            rec[f"rho_{m}"] = float(sub[sub["method"] == m]["spearman"].mean())
        for ref in ("chemberta", "feature_only", "equal_avg", "concat", "free_gamma_is", "shrink_gamma_is", "gric_oof"):
            p_ref = np.concatenate([s[f"pred__{ref}"].astype(np.float64) for s in ordered_seeds])
            pt, lo, hi = _cluster_mae_ci(canons, yt, p_is, p_ref)
            rec[f"dmae_vs_{ref}"] = pt
            rec[f"ci_lo_vs_{ref}"] = lo
            rec[f"ci_hi_vs_{ref}"] = hi
        ci_rows.append(rec)
    pd.DataFrame(ci_rows).to_csv(out / "table_s14_ext_chemberta_intervals.csv", index=False)

    # 3. 9 Temporal OpenADMET-ExpansionRx scarce-budget assays (Table S20)
    tmp_cells = [load_arrays(p) for p in sorted((source / "temporal").glob("*.npz"))]
    if len(tmp_cells) != 9:
        raise ValueError("Expected 9 temporal ChemBERTa assays")
    n_groups = int(tmp_cells[0]["n_groups_total"])
    boot_weights = np.random.default_rng(1729).multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=2000)
    methods = [str(m) for m in tmp_cells[0]["methods"]]
    m_idx = {m: i for i, m in enumerate(methods)}
    assay_rows, err_pools = [], defaultdict(list)
    ep_order = ("logd", "ksol", "hlm", "mlm", "caco_papp", "caco_efflux", "mppb", "mbpb", "mgmb")
    by_ep = {str(c["endpoint"]): c for c in tmp_cells}
    for ep in ep_order:
        c = by_ep[ep]
        cl_k = c["cluster_keep"].astype(np.int64)
        sc_a = float(c["scale"])
        for pol in ("sum3000", "mean3"):
            for b_str in [str(b) for b in c["budgets"]]:
                key_e = f"err__{pol}__{b_str}"
                if key_e not in c:
                    continue
                me = c[key_e].astype(np.float64)
                gv = c[f"gammas__{pol}__{b_str}"].astype(np.float64)
                mv = me.mean(axis=1)
                cb_mae = float(mv[m_idx["chemberta"]])
                rec_t = {
                    "policy": pol, "budget": b_str, "endpoint": ep, "assay": str(c["assay"]),
                    "n_fit_early": int(c["n_fit_early"]), "n_adapt_pool": int(c["n_adapt_pool"]),
                    "n_test": int(c["n_test"]), "n_scaffolds": int(c["n_scaffolds"]), "scale": sc_a,
                    "g_free_med": float(gv[0]), "g_free_sd": float(gv[1]),
                    "g_shrink_med": float(gv[2]), "w_cv_med": float(gv[3]),
                }
                for m in methods:
                    rec_t[f"mae_{m}"] = float(mv[m_idx[m]])
                    rec_t[f"rel_vs_cb_{m}_pct"] = float(100.0 * (cb_mae - mv[m_idx[m]]) / cb_mae)
                assay_rows.append(rec_t)
                err_pools[pol, b_str].append((ep, sc_a, me, cl_k))
    pd.DataFrame(assay_rows).to_csv(out / "temporal_chemberta_assays.csv", index=False)

    contrasts = (
        ("gric_vs_chemberta", "gric", "chemberta"),
        ("gric_vs_feature", "gric", "feature_only"),
        ("gric_vs_affine", "gric", "affine"),
        ("gric_vs_equal_avg", "gric", "equal_avg"),
        ("gric_vs_weighted_avg", "gric", "weighted_avg"),
        ("gric_vs_free_gamma", "gric", "free_gamma"),
        ("gric_vs_clipped_gamma", "gric", "clipped_gamma"),
        ("gric_vs_shrink_gamma", "gric", "shrink_gamma"),
        ("gric_vs_concat", "gric", "concat"),
        ("shrink_vs_free_gamma", "shrink_gamma", "free_gamma"),
        ("shrink_vs_chemberta", "shrink_gamma", "chemberta"),
        ("shrink_vs_feature", "shrink_gamma", "feature_only"),
    )
    macro_rows = []
    for (pol, b_str), items in sorted(err_pools.items()):
        pt_arr = np.stack([me.mean(axis=1) for _, _, me, _ in items], axis=0)
        sc_arr = np.asarray([sc_a for _, sc_a, _, _ in items])[:, None]
        bt_list = []
        for _, _, me, ck in items:
            cg = np.bincount(ck, minlength=n_groups).astype(np.float64)
            sg = np.stack([np.bincount(ck, weights=me[mi], minlength=n_groups) for mi in range(len(methods))], axis=0)
            bt_list.append((boot_weights @ sg.T) / (boot_weights @ cg)[:, None])
        bt_arr = np.stack(bt_list, axis=0)
        both_cnts = {
            k: int(((pt_arr[:, m_idx[m]] < pt_arr[:, m_idx["chemberta"]] - 1e-12) &
                    (pt_arr[:, m_idx[m]] < pt_arr[:, m_idx["feature_only"]] - 1e-12)).sum())
            for k, m in (("both_gric", "gric"), ("both_shrink", "shrink_gamma"), ("both_free", "free_gamma"),
                         ("both_wavg", "weighted_avg"), ("both_eq", "equal_avg"))
        }
        for c_name, ml, mr in contrasts:
            il, ir = m_idx[ml], m_idx[mr]
            norm_pt = float(np.mean(100.0 * (pt_arr[:, ir] - pt_arr[:, il]) / sc_arr[:, 0]))
            norm_bt = np.mean(100.0 * (bt_arr[:, :, ir] - bt_arr[:, :, il]) / sc_arr, axis=0)
            n_lo, n_hi = np.quantile(norm_bt, [0.025, 0.975])
            rel_pt = 100.0 * (pt_arr[:, ir] - pt_arr[:, il]) / pt_arr[:, ir]
            rel_bt = np.mean(100.0 * (bt_arr[:, :, ir] - bt_arr[:, :, il]) / bt_arr[:, :, ir], axis=0)
            r_lo, r_hi = np.quantile(rel_bt, [0.025, 0.975])
            macro_rows.append({
                "policy": pol, "budget": b_str, "n_assays": len(items), "contrast": c_name,
                "left": ml, "right": mr, "wins": int((pt_arr[:, il] < pt_arr[:, ir] - 1e-12).sum()),
                "norm_mae_red_pct": norm_pt, "norm_ci_lo": float(n_lo), "norm_ci_hi": float(n_hi),
                "rel_mae_red_mean_pct": float(np.mean(rel_pt)), "rel_mae_red_med_pct": float(np.median(rel_pt)),
                "rel_ci_lo": float(r_lo), "rel_ci_hi": float(r_hi), **both_cnts,
            })
    pd.DataFrame(macro_rows).to_csv(out / "temporal_chemberta_macro.csv", index=False)

    # 4. 6 Biogen published-split ChemBERTa assays matching GROVER splits (Table 9, Table S26)
    bpub_src = source / "biogen_published"
    if bpub_src.exists():
        bpub_blocks = defaultdict(list)
        for path in sorted(bpub_src.glob("*.npz")):
            d = load_arrays(path)
            bpub_blocks[str(d["assay"])].append(d)
        bpub_rows = []
        for tag in ("ep20", "valbest"):
            for assay_k in ("HLM", "MDR1_ER", "Sol", "hPPB", "rPPB", "RLM"):
                s_arr = five_seeds(bpub_blocks[assay_k])
                s0 = s_arr[0]
                yt = s0["y"].astype(np.float64)
                canon_t = s0["canonical"]
                dup_m = s0["own_train_overlap"].astype(bool)
                nov_m = s0["novel_train_scaffold"].astype(bool)
                no_dup_m = ~dup_m
                _, cl_i = np.unique(canon_t, return_inverse=True)
                n_cl = int(cl_i.max()) + 1
                draws = np.random.RandomState(20261115).multinomial(n_cl, np.ones(n_cl) / n_cl, size=2000)
                denoms = draws @ np.bincount(cl_i)

                p_map = {
                    "feature_only": [a["pred__feature_only"].astype(np.float64) for a in s_arr],
                    **{
                        m: [a[f"pred__{tag}__{m}"].astype(np.float64) for a in s_arr]
                        for m in (
                            "chemberta", "equal_avg", "weighted_avg", "concat",
                            "free_gamma_is", "shrink_gamma_is", "clipped_gamma_is", "gric_is",
                        )
                    },
                }
                rec_b = {
                    "protocol": tag,
                    "assay": assay_k,
                    "n_fit": int(s0["n_fit"]),
                    "n_test": len(yt),
                    "n_dup": int(dup_m.sum()),
                    "n_novscaf": int(nov_m.sum()),
                    "g_free": float(np.mean([float(a[f"g_free__{tag}"]) for a in s_arr])),
                    "g_sh30": float(np.mean([float(a[f"g_sh30__{tag}"]) for a in s_arr])),
                    "gamma_star": float(np.mean([float(a[f"gamma_star__{tag}"]) for a in s_arr])),
                    "best_ep_mean": float(np.mean([int(a["best_ep"]) for a in s_arr])),
                    "w_val_mean": float(np.mean([float(a[f"w_val__{tag}"]) for a in s_arr])),
                }
                for sfx, msk in (("", np.ones(len(yt), dtype=bool)), ("_nodup", no_dup_m), ("_novscaf", nov_m)):
                    for m_n, plist in p_map.items():
                        rec_b[f"mae_{m_n}{sfx}"] = float(np.mean([np.mean(np.abs(yt[msk] - p_v[msk])) for p_v in plist]))
                row_gric = np.mean([np.abs(yt - p_v) for p_v in p_map["gric_is"]], axis=0)
                bt_gric = (draws @ np.bincount(cl_i, weights=row_gric, minlength=n_cl)) / denoms
                for ref_m in ("chemberta", "feature_only", "equal_avg", "weighted_avg", "free_gamma_is", "shrink_gamma_is", "concat"):
                    row_ref = np.mean([np.abs(yt - p_v) for p_v in p_map[ref_m]], axis=0)
                    bt_ref = (draws @ np.bincount(cl_i, weights=row_ref, minlength=n_cl)) / denoms
                    ci_b = np.percentile(100.0 * (bt_gric / bt_ref - 1.0), [2.5, 97.5])
                    rec_b[f"rel_gric_vs_{ref_m}_pct"] = float(100.0 * (row_gric.mean() / row_ref.mean() - 1.0))
                    rec_b[f"ci_lo_gric_vs_{ref_m}_pct"] = float(ci_b[0])
                    rec_b[f"ci_hi_gric_vs_{ref_m}_pct"] = float(ci_b[1])
                bpub_rows.append(rec_b)
        pd.DataFrame(bpub_rows).to_csv(out / "biogen_published_chemberta_summary.csv", index=False)


SCORE = {"tdc": score_tdc, "external": score_external, "grover": score_grover,
         "expansionrx": score_expansion, "chemberta": score_chemberta}
