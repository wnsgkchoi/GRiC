"""Stage only the data and scoring source consumed by the portable replay."""

from functools import lru_cache
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from gric import (
    DEFAULT_RIDGE_ALPHA,
    FreeSlopeGRiC,
    GRiC,
    LogitOffsetGRiC,
    PROBABILITY_CLIP_EPS,
    closed_form_ridge,
)
from recap.correction.residual import apply_additive
from recap.data.datasets import ADMET_DATASETS
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.baselines.readouts import stacking_input
from recap.preprocess.manual import preprocess_manual
from sklearn.model_selection import KFold


ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "Revision/phase_1"
SUPPORT_EV = ROOT / "writing_progress/support/T2_Gemini/evidence"
EXTERNAL = PHASE / "research_auto12h_20261110_0030"
RIGOR = PHASE / "research_rigor_extension_20261117_135728"
GROVER = PHASE / "research_oof12h_20261115_0720"
E1 = PHASE / "research_final12h_20261111_2024"
EXPANSION = PHASE / "anchor_label_budget_20261119"
GROVER_ROWS = ("y", "canonical", "test_indices", "tdc_overlap", "own_train_overlap")
PENALTIES = ("sum3000", "mean3")


def read_json(path):
    return json.loads(path.read_text())


def save(out, block, name, arrays):
    folder = out / block
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / f"{name}.npz", **arrays)


def predictions(values):
    return {key: values[key] for key in values if key.startswith("pred__")}


def stage_tdc(out):
    for path in sorted((PHASE / "results/e1_fresh").glob("part*/*/seed_*/evaluation/pairs/*.npz")):
        with np.load(path, allow_pickle=False) as data:
            keys = ("dataset", "seed", "task", "metric", "y", "drug", "source", "source_row_id")
            rows = {key: data[key] for key in keys} | predictions(data)
        dataset, seed, task = str(rows["dataset"]), int(rows["seed"]), str(rows["task"])
        name = f"{dataset}/seed_{seed:03d}"
        with np.load(PHASE / "results/joint_ensemble_v1" / name / "predictions.npz",
                     allow_pickle=False) as controls:
            test = controls["split"] == "test"
            for key in ("source", "source_row_id", "drug", "y"):
                np.testing.assert_array_equal(rows[key], controls[key][test])
            rows.update({key: value[test] for key, value in predictions(controls).items()})

        sp = load_split(dataset, seed)
        y_all = load_labels(dataset, sp).astype(np.float64)
        fit_mask = sp["split"].isin(["train", "valid"]).to_numpy()
        te_mask = sp["split"].eq("test").to_numpy()
        with np.load(path.parents[2] / "gnn_trainval.npz", allow_pickle=False) as gtv:
            idx_sp = pd.MultiIndex.from_arrays([gtv["source"], gtv["source_row_id"]]).get_indexer(
                pd.MultiIndex.from_frame(sp[["source", "source_row_id"]])
            )
            p_all = gtv["pred"][idx_sp].astype(np.float64)
        if task == "classification":
            p_all = np.clip(p_all, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
        x_std = preprocess_manual(load_features("all", dataset, sp)[0], fit_mask).astype(np.float64)
        c_is = closed_form_ridge(x_std[fit_mask], y_all[fit_mask] - p_all[fit_mask], x_std[te_mask], alpha=DEFAULT_RIDGE_ALPHA)
        pred_res_is = apply_additive(p_all[te_mask], c_is.astype(np.float32), 1.0, task)
        stk_x = stacking_input(x_std, p_all, p_all, fit_mask).astype(np.float64)
        pred_stk_is = closed_form_ridge(stk_x[fit_mask], y_all[fit_mask], stk_x[te_mask], alpha=DEFAULT_RIDGE_ALPHA).astype(np.float32)
        if task == "classification":
            pred_stk_is = np.clip(pred_stk_is, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)

        te_index = pd.MultiIndex.from_frame(sp.loc[te_mask, ["source", "source_row_id"]])
        row_order = te_index.get_indexer(pd.MultiIndex.from_arrays([rows["source"], rows["source_row_id"]]))
        np.testing.assert_array_equal(sp.loc[te_mask, "source_row_id"].to_numpy()[row_order], rows["source_row_id"])
        rows["pred__residual_is"] = pred_res_is[row_order]
        rows["pred__stacking_is"] = pred_stk_is[row_order]
        rows["pred__equal_avg_fixed"] = (
            0.5 * rows["pred__gnn_only"].astype(np.float64)
            + 0.5 * rows["pred__manual_fixed"].astype(np.float64)
        ).astype(np.float32)
        save(out, "gcn", f"{dataset}_{seed:03d}", rows)

    contexts = read_json(RIGOR / "CONTEXTS.json")
    for entry in read_json(RIGOR / "FROZEN_PLAN_V2.json")["cells"]:
        ctx = contexts[entry["context"]]
        if entry["section"] != "A" or ctx["n"] != ctx["n_full"]:
            continue
        folder = RIGOR / "cells" / entry["id"]
        with np.load(folder / "evaluation_rows.npz", allow_pickle=False) as data:
            test = data["test"]
            rows = {key: data[key][test] for key in ("y", "source", "source_row_id", "canonical")}
            rows["clean_test"] = data["clean_test"][test]
        readouts = Path(read_json(folder / "OUTPUTS.json")["fixed20"]["readouts"])
        with np.load(readouts, allow_pickle=False) as data:
            rows.update({f"pred__{key}": data[key][test] for key in data.files})
        rows.update(dataset=ctx["dataset"], metric=ctx["metric"], task=ctx["task"], seed=entry["seed"])
        save(out, "dmpnn", f"{ctx['dataset']}_{entry['seed']:03d}", rows)


@lru_cache(maxsize=2)
def _external_feature_matrix(source_name: str) -> np.ndarray:
    with np.load(EXTERNAL / "results/b2_inputs" / f"{source_name}_features.npz", allow_pickle=False) as z:
        return z["x"]


def stage_external(out):
    root = EXTERNAL / "results"
    for entry in read_json(root / "b2_inputs/frozen_plan.json")["entries"]:
        source, assay, seed = entry["source"], entry["assay_id"], entry["seed"]
        cell = Path(source) / assay / f"seed_{seed:03d}"
        folder = root / "b2_scores" / cell
        fit = np.asarray(entry["dev_indices"], dtype=np.int64)
        with np.load(folder / "predictions.npz", allow_pickle=False) as data:
            test = data["test_indices"]
            np.testing.assert_array_equal(test, entry["test_indices"])
            rows = {key: data[key][test] for key in ("y", "canonical", "tdc_any_overlap")}
            rows.update({key: value[test] for key, value in predictions(data).items()})
        y_full = np.load(root / "b2_inputs" / f"{source}_{assay}_labels.npy")
        fit_mask = np.isin(np.arange(len(y_full)), fit)
        x_std = preprocess_manual(_external_feature_matrix(source), fit_mask)
        with np.load(root / "b2_graphs" / cell / "graph_arrays.npz", allow_pickle=False) as g_arr:
            p_full = g_arr["p_d"]
        np.testing.assert_array_equal(p_full[test], rows["pred__graph_d"])
        rows["pred__gric_is"] = (
            p_full[test] + Ridge(alpha=DEFAULT_RIDGE_ALPHA).fit(x_std[fit], y_full[fit] - p_full[fit]).predict(x_std[test]).astype(np.float64)
        )
        rows.update(source=source, assay=entry["assay"], assay_id=assay, seed=seed, test_indices=test)
        save(out, "b2", f"{source}_{assay}_{seed:03d}", rows)


@lru_cache(maxsize=8)
def _grover_input_arrays(input_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(input_path, allow_pickle=False) as data:
        return (
            data["x"],
            data["y"].astype(np.float64),
            data["canonical"],
            data["scaffold"],
            data["tdc_overlap"],
        )


def stage_grover(out):
    for entry in read_json(GROVER / "results/inputs/CELLS.json")["entries"]:
        base, assay, seed = entry["base"], entry["assay"], entry["seed"]
        name = f"{base}_{assay}_{seed:03d}"
        cell = Path(base) / assay / f"seed_{seed:03d}" / "predictions.npz"
        meta = dict(base=base, assay=assay, seed=seed)
        with np.load(Path(entry["original_baseline"]) / "predictions.npz", allow_pickle=False) as baseline:
            rows = {key: baseline[key] for key in GROVER_ROWS}
        test = rows["test_indices"]
        fit, valid = np.array(entry["gradient_FR"]), np.array(entry["checkpoint_V"])
        if set(test) & (set(fit) | set(valid)):
            raise ValueError(f"Test rows used in fit or validation: {cell}")
        x_raw, y_all, canonical, scaffold, tdc_ov = _grover_input_arrays(str(entry["input"]))
        if set(canonical[fit]) & set(canonical[valid]):
            raise ValueError(f"Validation molecules used in fit: {cell}")
        np.testing.assert_array_equal(canonical[test], rows["canonical"])
        np.testing.assert_array_equal(tdc_ov[test], rows["tdc_overlap"])
        np.testing.assert_array_equal(y_all[test], rows["y"])
        if set(canonical[valid]) & set(rows["canonical"][~rows["own_train_overlap"]]):
            raise ValueError(f"Validation molecule missed by overlap mask: {cell}")
        pub_train = np.setdiff1d(np.arange(len(y_all)), test)
        nov_scaf = ~np.isin(scaffold[test], scaffold[pub_train])
        rows.update(
            valid_y=y_all[valid],
            valid_indices=valid,
            n_fit=len(fit),
            s26_novel_scaffold=nov_scaf,
        )
        with np.load(GROVER / "results/corrections" / cell, allow_pickle=False) as data:
            p_all = data["pred__A0__native"].astype(np.float64)
            rows.update({key: value[test] for key, value in predictions(data).items()})
            valid_methods = ["A0__native", *(f"A0__manual_direct__{p}" for p in PENALTIES)]
            rows.update({f"valid__{method}": data[f"pred__{method}"][valid] for method in valid_methods})
        with np.load(GROVER / "results/matched_fold_targets" / cell, allow_pickle=False) as mf:
            rows.update(
                s26_fold_unseen=mf["pred__A0__fold_UNSEEN__sum3000"][test].astype(np.float64),
                s26_fold_seen1=mf["pred__A0__fold_SEEN1__sum3000"][test].astype(np.float64),
                s26_fold_seen2=mf["pred__A0__fold_SEEN2__sum3000"][test].astype(np.float64),
            )
        fit_mask = np.isin(np.arange(len(y_all)), fit)
        x_std = preprocess_manual(x_raw, fit_mask).astype(np.float64)
        _, sv_gammas = _slope_variants_np(
            x_std[fit], p_all[fit], y_all[fit], x_std[test], p_all[test], lam=DEFAULT_RIDGE_ALPHA
        )
        sv_preds, _ = _slope_variants_np(
            x_std[fit], p_all[fit], y_all[fit], x_std[test], p_all[test], lam=DEFAULT_RIDGE_ALPHA
        )
        p_perp = sv_preds["_p_perp_te"]
        u_te = y_all[test] - sv_preds["feature_only"]
        rows.update(
            s26_equal_avg=0.5 * p_all[test] + 0.5 * rows["pred__A0__manual_direct__sum3000"].astype(np.float64),
            s26_g_free=float(sv_gammas["g_free"]),
            s26_gamma_star=float((p_perp @ u_te) / (p_perp @ p_perp + 1e-12)),
        )
        save(out, "corrections", name, rows | meta)
        with np.load(E1 / "results/e1_external" / cell, allow_pickle=False) as data:
            e1 = {key: data[key] for key in GROVER_ROWS} | predictions(data)
        save(out, "coefficient", name, e1 | meta)

    geometry = pd.read_csv(E1 / "results/penalty_geometry/ALL_COEFFICIENT_COMPARISONS.csv")
    columns = ["base", "assay", "seed", "head", "policy", "n_R", "p_sd_R", "target_sd_R",
               "free_raw_slope", "direct_raw_slope", "free_alpha", "direct_alpha"]
    geometry[columns].to_csv(out / "coefficient_inputs.csv", index=False)
    shutil.copyfile(GROVER / "results/summary/protocol_costs/FIVE_SEED_BLOCKS.csv",
                    out / "measured_costs.csv")


def stage_expansion(out):
    inputs = EXPANSION / "results"
    for name in ("plan.json", "test_structures.csv", "prediction_seal.json"):
        shutil.copyfile(inputs / name, out / name)
    reference = read_json(inputs / "evaluation.json")
    (out / "label_sha256.txt").write_text(reference["label_sha256"] + "\n")
    (out / "source").mkdir()
    label = "expansion_data_test.csv"
    shutil.copyfile(inputs / "source" / label, out / "source" / label)
    (out / "predictions").mkdir()
    for path in sorted((inputs / "predictions").glob("*.npz")):
        shutil.copyfile(path, out / "predictions" / path.name)


def _slope_variants_np(x_tr, p_tr, y_tr, x_te, p_te, lam=DEFAULT_RIDGE_ALPHA):
    n, d = x_tr.shape
    xm = x_tr.mean(axis=0, keepdims=True)
    pm = float(p_tr.mean())
    ym = float(y_tr.mean())
    xc = x_tr - xm
    xtec = x_te - xm
    pc = p_tr - pm
    yc = y_tr - ym
    yp = np.column_stack([yc, pc])
    if n <= d:
        gram = xc @ xc.T
        gram[np.diag_indices_from(gram)] += lam
        dual = np.linalg.solve(gram, yp)
        w = xc.T @ dual
        s_yp = lam * dual
    else:
        cov = xc.T @ xc
        cov[np.diag_indices_from(cov)] += lam
        w = np.linalg.solve(cov, xc.T @ yp)
        s_yp = yp - xc @ w
    q_te = xtec @ w
    sy, sp = s_yp[:, 0], s_yp[:, 1]
    denom = float(pc @ sp)
    num_delta = float(pc @ (sy - sp))
    p_var = float(np.var(p_tr))
    g_free = 1.0 + (num_delta / (denom + 1e-12) if denom > 1e-10 else 0.0)
    g_clip = float(np.clip(g_free, 0.0, 1.0))
    g_sh30 = 1.0 + (num_delta / (denom + 30.0 * p_var + 1e-12))
    g_sh3000 = 1.0 + (num_delta / (denom + 3000.0 * p_var + 1e-12))
    pred_feat = ym + q_te[:, 0]
    rp_te = pm + q_te[:, 1]
    p_perp_te = p_te - rp_te
    return (
        {
            "feature_only": pred_feat,
            "gric_is": pred_feat + p_perp_te,
            "free_gamma_is": pred_feat + g_free * p_perp_te,
            "clipped_gamma_is": pred_feat + g_clip * p_perp_te,
            "shrink_gamma_is": pred_feat + g_sh30 * p_perp_te,
            "shrink3000_gamma_is": pred_feat + g_sh3000 * p_perp_te,
            "_c_is": (ym - pm) + (q_te[:, 0] - q_te[:, 1]),
            "_p_perp_te": p_perp_te,
        },
        {"g_free": g_free, "g_clip": g_clip, "g_sh30": g_sh30, "g_sh3000": g_sh3000},
    )


def stage_chemberta(out):
    # 1. 22 TDC endpoints x 5 seeds (110 cells)
    for dataset in ADMET_DATASETS:
        metric, task = metric_and_task(dataset)
        clf = task == "classification"
        for seed in range(1, 6):
            if (out / "tdc" / f"{dataset}_{seed:03d}.npz").exists():
                continue
            sp = load_split(dataset, seed).sort_values(["source", "source_row_id"]).reset_index(drop=True)
            y_all = load_labels(dataset, sp).astype(np.float64)
            fit_mask = sp["split"].isin(["train", "valid"]).to_numpy()
            te_mask = ~fit_mask
            x_std = preprocess_manual(load_features("all", dataset, sp)[0], fit_mask).astype(np.float64)
            x_tr, x_te = x_std[fit_mask], x_std[te_mask]
            with np.load(SUPPORT_EV / "tdc_chemberta_preds" / f"{dataset}_seed{seed:03d}.npz", allow_pickle=False) as z:
                p_fit = z["p_fit"].astype(np.float64)
                p_test = z["p_test"].astype(np.float64)
                pred_concat_raw = z["pred_concat_raw"].astype(np.float64)
            p_fit_c = np.clip(p_fit, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if clf else p_fit
            p_test_c = np.clip(p_test, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if clf else p_test
            y_fit, y_te = y_all[fit_mask], y_all[te_mask]
            raw_sv, gammas = _slope_variants_np(x_tr, p_fit_c, y_fit, x_te, p_test_c)

            def fin(arr):
                return np.clip(arr, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if clf else arr

            pred_gric = apply_additive(p_test_c, raw_sv["_c_is"].astype(np.float32), 1.0, task).astype(np.float64)
            pred_feat = fin(raw_sv["feature_only"])
            pred_logit = (
                LogitOffsetGRiC(alpha=DEFAULT_RIDGE_ALPHA, preprocess=False)
                .fit(x_tr, y_fit, p_fit_c)
                .predict(x_te, p_test_c)
                .astype(np.float64)
                if clf
                else pred_gric
            )
            p_perp_te = raw_sv["_p_perp_te"]
            u_te = y_te - raw_sv["feature_only"]
            gamma_star = float((p_perp_te @ u_te) / (p_perp_te @ p_perp_te + 1e-12))
            rows = {
                "dataset": dataset,
                "seed": seed,
                "task": task,
                "metric": metric,
                "n_fit": int(fit_mask.sum()),
                "source": sp.loc[te_mask, "source"].to_numpy(dtype=str),
                "source_row_id": sp.loc[te_mask, "source_row_id"].to_numpy(dtype=np.int64),
                "drug": sp.loc[te_mask, "drug"].to_numpy(dtype=str),
                "y": y_te,
                "pred__chemberta": p_test_c,
                "pred__feature_only": pred_feat,
                "pred__equal_avg": 0.5 * p_test_c + 0.5 * pred_feat,
                "pred__concat": fin(pred_concat_raw),
                "pred__gric_is": pred_gric,
                "pred__free_gamma_is": fin(raw_sv["free_gamma_is"]),
                "pred__clipped_gamma_is": fin(raw_sv["clipped_gamma_is"]),
                "pred__shrink_gamma_is": fin(raw_sv["shrink_gamma_is"]),
                "pred__shrink3000_gamma_is": fin(raw_sv["shrink3000_gamma_is"]),
                "pred__logit_or_gric_is": pred_logit,
                **gammas,
                "gamma_star": gamma_star,
                "rms_is": float(np.sqrt(np.mean((y_fit - p_fit_c) ** 2))),
                "norm_c_is": float(np.sqrt(np.mean(raw_sv["_c_is"] ** 2))),
            }
            save(out, "tdc", f"{dataset}_{seed:03d}", rows)

    # 2. 11 external Biogen/ASAP assays x 5 seeds (55 cells)
    ext_df = pd.read_csv(SUPPORT_EV / "expE_chemberta_external.csv")
    ext_meta = (
        ext_df[(ext_df["subset"] == "official") & (ext_df["method"] == "gric_is")]
        .set_index(["source", "assay_id", "seed"])
    )
    for path in sorted((SUPPORT_EV / "ext_chemberta_preds").glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            src, aid, seed = str(z["source"]), str(z["assay_id"]), int(z["seed"])
            if (out / "external" / f"{src}_{aid}_{seed:03d}.npz").exists():
                continue
            m_row = ext_meta.loc[(src, aid, seed)]
            rows_e = {
                "source": src,
                "assay_id": aid,
                "assay": str(z["assay"]),
                "seed": seed,
                "n_fit": int(z["n_fit"]),
                "canon_test": z["canon_test"].astype(str),
                "tdc_overlap_test": z["tdc_overlap_test"].astype(bool),
                "y": z["y_test"].astype(np.float64),
                "pred__chemberta": z["p_test"].astype(np.float64),
                "pred__feature_only": z["pred_feat"].astype(np.float64),
                "pred__equal_avg": z["pred_equal_avg"].astype(np.float64),
                "pred__concat": z["pred_concat"].astype(np.float64),
                "pred__gric_is": z["pred_gric_is"].astype(np.float64),
                "pred__free_gamma_is": z["pred_free_gamma_is"].astype(np.float64),
                "pred__clipped_gamma_is": z["pred_clipped_gamma_is"].astype(np.float64),
                "pred__shrink_gamma_is": z["pred_shrink_gamma_is"].astype(np.float64),
                "pred__gric_oof": z["pred_gric_oof"].astype(np.float64),
                "g_free": float(z["g_free"]),
                "g_sh30": float(z["g_sh30"]),
                "gamma_star": float(m_row["gamma_star"]),
                "rms_is": float(m_row["rms_is"]),
                "rms_oof": float(m_row["rms_oof"]),
                "norm_c_is": float(m_row["norm_c_is"]),
                "norm_c_oof": float(m_row["norm_c_oof"]),
            }
            save(out, "external", f"{src}_{aid}_{seed:03d}", rows_e)

    # 3. 9 temporal OpenADMET-ExpansionRx scarce-budget assays (9 endpoint error cells)
    exp_in = EXPANSION / "results"
    plan = read_json(exp_in / "plan.json")
    test_df = pd.read_csv(exp_in / "test_structures.csv")
    labels_df = pd.read_csv(exp_in / "source/expansion_data_test.csv")
    with np.load(exp_in / "features.npz", allow_pickle=False) as fz:
        feat_df = pd.DataFrame(fz["features"], index=fz["drugs"])
    _, cluster_all = np.unique(test_df["scaffold"].to_numpy(), return_inverse=True)
    n_groups = int(cluster_all.max() + 1)
    weights = np.array([i / 20 for i in sorted(range(21), key=lambda i: (abs(i - 10), i))])
    methods = (
        "chemberta", "mean_shift", "affine", "feature_only", "equal_avg",
        "weighted_avg", "gric", "free_gamma", "clipped_gamma", "shrink_gamma", "concat",
    )
    ep_map = {
        "logd": "LogD", "ksol": "KSOL", "hlm": "HLM CLint", "mlm": "MLM CLint",
        "caco_papp": "Caco-2 Permeability Papp A>B", "caco_efflux": "Caco-2 Permeability Efflux",
        "mppb": "MPPB", "mbpb": "MBPB", "mgmb": "MGMB",
    }
    for ep, col in ep_map.items():
        if (out / "temporal" / f"{ep}.npz").exists():
            continue
        earlier = pd.read_csv(exp_in / f"{ep}_earlier.csv")
        fit_idx = np.flatnonzero(earlier["role"] == "fit")
        adapt_idx = np.flatnonzero(earlier["role"] == "adaptation")
        y_earlier = earlier["y"].to_numpy(dtype=np.float64)
        scale_a = float(plan["endpoints"][ep]["scale"])
        drugs_all = [*earlier["drug"].tolist(), *test_df["drug"].tolist()]
        x_all = feat_df.loc[drugs_all].to_numpy(dtype=np.float64)
        x_ad, x_te_all = x_all[adapt_idx], x_all[len(earlier) :]
        raw_t = pd.to_numeric(labels_df[col], errors="coerce").to_numpy(dtype=np.float64)
        y_tf = raw_t if ep == "logd" else np.log10(1.0 + np.maximum(raw_t, 0.0))
        keep = np.isfinite(y_tf) & test_df["novel"].to_numpy(dtype=bool)
        y_te_keep, cl_keep = y_tf[keep], cluster_all[keep]

        cases = []
        for d_seed in (2001, 2002, 2003, 2004, 2005):
            perm = np.random.default_rng(d_seed).permutation(len(adapt_idx))
            for b_int in (32, 64, 128):
                if b_int < len(adapt_idx):
                    cases.append((str(b_int), perm[:b_int]))
        cases.append(("full", np.arange(len(adapt_idx))))

        errs_by_key = {}
        gammas_by_key = {}
        for seed in range(1, 6):
            with np.load(SUPPORT_EV / "expK_expansionrx_chemberta_preds" / f"{ep}_seed{seed:03d}.npz", allow_pickle=False) as zp:
                p_all = zp["p_all"].astype(np.float64)
                h_all = zp["h_all"].astype(np.float64)
            p_ad, p_te = p_all[adapt_idx], p_all[len(earlier) :][keep]
            h_ad, h_te = h_all[adapt_idx], h_all[len(earlier) :][keep]
            y_ad = y_earlier[adapt_idx]

            def clip_ep(v):
                return v if ep == "logd" else np.maximum(v, 0.0)

            for pol, a_fn in (("sum3000", lambda n: (3000.0, 30.0)), ("mean3", lambda n: (3.0 * n, 30.0 * n / 32.0))):
                for b_str, pos in cases:
                    a_val, sp_val = a_fn(len(pos))
                    n_c = len(pos)
                    raw_b = np.vstack([x_ad[pos], x_te_all[keep]])
                    cm = np.zeros(len(raw_b), dtype=bool)
                    cm[:n_c] = True
                    xs = preprocess_manual(raw_b, cm).astype(np.float64)
                    xc, xt = xs[:n_c], xs[n_c:]
                    hm = h_ad[pos].mean(axis=0, keepdims=True)
                    hsd = np.where(h_ad[pos].std(axis=0, keepdims=True) > 1e-12, h_ad[pos].std(axis=0, keepdims=True), 1.0)
                    hxc, hxt = np.column_stack([(h_ad[pos] - hm) / hsd, xc]), np.column_stack([(h_te - hm) / hsd, xt])
                    pc_d, yc_d = p_ad[pos], y_ad[pos]
                    pf = closed_form_ridge(xc, yc_d, xt, alpha=a_val)
                    cv_m = np.zeros(len(weights), dtype=np.float64)
                    for tr_f, va_f in KFold(n_splits=3, shuffle=True, random_state=9173).split(xc):
                        f_va = closed_form_ridge(xc[tr_f], yc_d[tr_f], xc[va_f], alpha=a_val * len(tr_f) / n_c)
                        mix_v = weights[:, None] * pc_d[va_f][None, :] + (1.0 - weights[:, None]) * f_va[None, :]
                        cv_m += np.sum(np.abs(clip_ep(mix_v) - yc_d[va_f][None, :]), axis=1)
                    wb = float(weights[int(np.argmin(cv_m))])
                    p_cen, y_cen = pc_d - pc_d.mean(), yc_d - yc_d.mean()
                    b_af = float(np.dot(p_cen, y_cen) / np.dot(p_cen, p_cen)) if np.dot(p_cen, p_cen) > 1e-12 else 0.0
                    a_af = float(yc_d.mean() - b_af * pc_d.mean())
                    fg_m = FreeSlopeGRiC(alpha=a_val, task="regression", preprocess=False).fit(xc, yc_d, pc_d)
                    sg_m = FreeSlopeGRiC(alpha=a_val, task="regression", slope_penalty=sp_val, preprocess=False).fit(xc, yc_d, pc_d)
                    pr_map = {
                        "chemberta": clip_ep(p_te),
                        "mean_shift": clip_ep(p_te + float(np.mean(yc_d - pc_d))),
                        "affine": clip_ep(a_af + b_af * p_te),
                        "feature_only": clip_ep(pf),
                        "equal_avg": clip_ep(0.5 * p_te + 0.5 * pf),
                        "weighted_avg": clip_ep(wb * p_te + (1.0 - wb) * pf),
                        "gric": clip_ep(GRiC(alpha=a_val, task="regression", preprocess=False).fit(xc, yc_d, pc_d).predict(xt, p_te)),
                        "free_gamma": clip_ep(fg_m.predict(xt, p_te)),
                        "clipped_gamma": clip_ep(FreeSlopeGRiC(alpha=a_val, task="regression", clip_gamma=(0.0, 1.0), preprocess=False).fit(xc, yc_d, pc_d).predict(xt, p_te)),
                        "shrink_gamma": clip_ep(sg_m.predict(xt, p_te)),
                        "concat": clip_ep(closed_form_ridge(hxc, yc_d, hxt, alpha=a_val)),
                    }
                    errs_by_key.setdefault((pol, b_str), []).append(
                        np.stack([np.abs(pr_map[m] - y_te_keep) for m in methods], axis=0)
                    )
                    gammas_by_key.setdefault((pol, b_str), []).append((float(fg_m.gamma_), float(sg_m.gamma_), wb))

        ep_bundle = {
            "endpoint": ep,
            "assay": col,
            "n_fit_early": len(fit_idx),
            "n_adapt_pool": len(adapt_idx),
            "n_test": int(keep.sum()),
            "n_scaffolds": len(np.unique(cl_keep)),
            "n_groups_total": n_groups,
            "scale": scale_a,
            "cluster_keep": cl_keep,
            "methods": np.asarray(methods, dtype=str),
            "budgets": np.asarray(sorted({b for _, b in errs_by_key}), dtype=str),
        }
        for (pol, b_str), elst in errs_by_key.items():
            ep_bundle[f"err__{pol}__{b_str}"] = np.mean(np.stack(elst, axis=0), axis=0)
            g_arr = np.asarray(gammas_by_key[(pol, b_str)], dtype=np.float64)
            ep_bundle[f"gammas__{pol}__{b_str}"] = np.array(
                [np.median(g_arr[:, 0]), np.std(g_arr[:, 0], ddof=1) if len(g_arr) > 1 else 0.0, np.median(g_arr[:, 1]), np.median(g_arr[:, 2])],
                dtype=np.float64,
            )
        save(out, "temporal", ep, ep_bundle)

    # 4. 6 Biogen published-split ChemBERTa assays x 5 seeds (30 cells matching GROVER splits)
    bpub_dir = SUPPORT_EV / "biogen_pub_chemberta_preds"
    if bpub_dir.exists():
        g_entries = {
            (e["assay"], int(e["seed"])): e
            for e in read_json(GROVER / "results/inputs/CELLS.json")["entries"]
            if e["base"] == "grover_graph"
        }
        grid_w = np.array([i / 10.0 for i in sorted(range(11), key=lambda i: (abs(i - 5), i))])
        for path in sorted(bpub_dir.glob("*.npz")):
            with np.load(path, allow_pickle=False) as z:
                assay = str(z["assay"])
                seed = int(z["seed"])
                e_g = g_entries[(assay, seed)]
                x_raw, y_all, _, _, _ = _grover_input_arrays(str(e_g["input"]))
                fit = np.asarray(e_g["gradient_FR"], dtype=np.int64)
                test = z["test_indices"].astype(np.int64)
                fit_m = np.isin(np.arange(len(y_all)), fit)
                x_std = preprocess_manual(x_raw, fit_m).astype(np.float64)
                x_tr, x_te = x_std[fit], x_std[test]
                y_tr, y_te = y_all[fit], z["y"].astype(np.float64)
                pf_te = z["pred_feature_only"].astype(np.float64)
                pf_va = z["pred_feature_valid"].astype(np.float64)
                y_va = z["valid_y"].astype(np.float64)
                row_b = {
                    "assay": assay,
                    "seed": seed,
                    "n_fit": int(z["n_fit"]),
                    "best_ep": int(z["best_ep"]),
                    "test_indices": test,
                    "canonical": z["canonical"].astype(str),
                    "y": y_te,
                    "own_train_overlap": z["own_train_overlap"].astype(bool),
                    "novel_train_scaffold": z["novel_train_scaffold"].astype(bool),
                    "pred__feature_only": pf_te,
                }
                for tag in ("ep20", "valbest"):
                    p_fit = z[f"p_fit_{tag}"].astype(np.float64)
                    p_va = z[f"p_val_{tag}"].astype(np.float64)
                    p_te = z[f"p_test_{tag}"].astype(np.float64)
                    sv, gm = _slope_variants_np(x_tr, p_fit, y_tr, x_te, p_te)
                    mae_g = np.abs(grid_w[:, None] * p_va + (1.0 - grid_w[:, None]) * pf_va - y_va).mean(axis=1)
                    w_v = float(grid_w[int(np.flatnonzero(mae_g <= mae_g.min() + 1e-12)[0])])
                    p_perp = sv["_p_perp_te"]
                    u_te = y_te - pf_te
                    row_b.update({
                        f"pred__{tag}__chemberta": p_te,
                        f"pred__{tag}__equal_avg": 0.5 * p_te + 0.5 * pf_te,
                        f"pred__{tag}__weighted_avg": w_v * p_te + (1.0 - w_v) * pf_te,
                        f"pred__{tag}__concat": z[f"pred_concat_{tag}"].astype(np.float64),
                        f"pred__{tag}__free_gamma_is": sv["free_gamma_is"],
                        f"pred__{tag}__shrink_gamma_is": sv["shrink_gamma_is"],
                        f"pred__{tag}__clipped_gamma_is": sv["clipped_gamma_is"],
                        f"pred__{tag}__gric_is": sv["gric_is"],
                        f"g_free__{tag}": float(gm["g_free"]),
                        f"g_sh30__{tag}": float(gm["g_sh30"]),
                        f"gamma_star__{tag}": float((p_perp @ u_te) / (p_perp @ p_perp + 1e-12)),
                        f"w_val__{tag}": w_v,
                    })
                save(out, "biogen_published", f"{assay}_{seed:03d}", row_b)


STAGE = {"tdc": stage_tdc, "external": stage_external, "grover": stage_grover,
         "expansionrx": stage_expansion, "chemberta": stage_chemberta}
