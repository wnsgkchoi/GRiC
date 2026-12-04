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
from recap.eval.metrics import score_metric
from snapshot import E1, EXPANSION, GROVER, PENALTIES, PHASE, read_json


HERE = Path(__file__).resolve().parent
VENDORED = HERE / "engines"


def _resolve_engine(primary: Path, vendored_name: str) -> Path:
    return primary if primary.exists() else (VENDORED / vendored_name)


ENGINES = {
    "tdc": (_resolve_engine(PHASE / "run_uncertainty.py", "run_uncertainty.py"),),
    "external": (),
    "grover": (
        _resolve_engine(GROVER / "scripts/reporting.py", "grover_reporting.py"),
        _resolve_engine(E1 / "scripts/reporting.py", "e1_reporting.py"),
    ),
    "expansionrx": (
        _resolve_engine(EXPANSION / "run.py", "expansionrx_run.py"),
        _resolve_engine(EXPANSION / "score.py", "expansionrx_score.py"),
    ),
}
COUNTS = {
    "tdc": {"gcn": 110, "dmpnn": 110},
    "external": {"b2": 55},
    "grover": {"corrections": 60, "coefficient": 60},
    "expansionrx": {"predictions": 90},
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
                table.append([data[f"pred__{name}"][order] for name in engine.METHODS])
            task, metric = str(first["task"]), str(first["metric"])
            groups, strata, _ = engine.canonical_groups(first["drug"], first["y"], task)
            _, estimates, draws = engine.bootstrap(first["y"], np.asarray(table), metric, groups, strata,
                                                   1000, np.random.default_rng(engine.RNG_SEED))
            for j, right in enumerate(engine.METHODS[1:]):
                low, high = np.percentile(draws[:, j], [2.5, 97.5])
                interval_rows.append(dict(dataset=dataset, task=task, metric=metric, left=engine.METHODS[0],
                                          right=right, paired_mean=estimates[:, j].mean(),
                                          paired_seed_sd=estimates[:, j].std(ddof=1),
                                          ci_lower=low, ci_upper=high, n_seeds=len(SEEDS), resamples=len(draws)))
    frame = pd.DataFrame(points)
    frame.to_csv(out / "scores.csv", index=False)
    summary = frame.groupby(["backbone", "dataset", "task", "metric", "scope", "variant"])["value"]
    summary.agg(mean="mean", seed_sd="std", n_seeds="count").reset_index().to_csv(
        out / "endpoint_summary.csv", index=False)
    pd.DataFrame(interval_rows).to_csv(out / "gcn_paired_intervals.csv", index=False)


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
    summary.agg(mean="mean", seed_sd="std", n_seeds="count").reset_index().to_csv(
        out / "endpoint_summary.csv", index=False)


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


SCORE = {"tdc": score_tdc, "external": score_external, "grover": score_grover,
         "expansionrx": score_expansion}
