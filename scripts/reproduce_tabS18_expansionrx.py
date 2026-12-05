#!/usr/bin/env python3
"""Reproduce locked-protocol OpenADMET-ExpansionRx temporal-split label-budget checks.

Manuscript coverage:
    - Supplementary Table S18: Locked-protocol temporal-split comparisons across nine
      OpenADMET-ExpansionRx regression assays and two GNN backbones (GCN, D-MPNN; 5 seeds)
      evaluating Joint [h; m] gamma=1 vs free gamma, the primary C=32 minus Full budget
      interaction, score-only GRiC vs bare GNNs and Feature-only ridge, simultaneous wins
      over both baselines, white-box Concat, and 3-fold CV-weighted averaging.

Stages:
    self-test  Verify ridge and free-slope algebra against scikit-learn references.
    prepare    Fetch pinned ExpansionRx train and blinded test CSVs and write plan.json.
    features   Compute 2,738-column five-family RDKit descriptors.
    backbone   Train early-campaign GCN and D-MPNN checkpoints (70% base pool).
    predict    Generate and record calibration predictions across C in {32, 128, full}.
    score      Verify prediction_seal.json and write macro_effects.csv and table_s18_summary.csv
               (supports both full fit workspaces and staged public replay bundles).

Example:
    python scripts/reproduce_tabS18_expansionrx.py self-test
    python scripts/reproduce_tabS18_expansionrx.py score --output frozen-inputs/expansionrx
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.linalg import eigh
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from recap.data.datasets import ADMET_DATASETS
from recap.features.blocks import block_families, family_fn
from recap.preprocess.manual import preprocess_encoder, preprocess_manual

DATA = "https://huggingface.co/datasets/openadmet/"
RELEASE = DATA + "openadmet-expansionrx-challenge-data/resolve/6b898ccc43d10d25b230fb09e22a6e30c30022b5/"
BLIND = DATA + ("openadmet-expansionrx-challenge-test-data-blinded/resolve/"
                "f4198a09ff232c445f9afef155424b7a5b573cc0/")
TRAIN_FILE = "expansion_data_train.csv"
BLIND_FILE = "expansion_data_test_blinded.csv"
TEST_FILE = "expansion_data_test.csv"
TRAIN_SHA = "c5214ad8c8a4d7d4d09082fcce24fe16c97a980a1e0873b91b8c8e474b79f6e4"
BLIND_SHA = "034d905d0b53654ce52ee724b22a4878a42caef2fcc121d437fe5a2cda7c9207"
ENDPOINTS = {
    "logd": "LogD", "ksol": "KSOL", "hlm": "HLM CLint", "mlm": "MLM CLint",
    "caco_papp": "Caco-2 Permeability Papp A>B", "caco_efflux": "Caco-2 Permeability Efflux",
    "mppb": "MPPB", "mbpb": "MBPB", "mgmb": "MGMB",
}
ARCHITECTURES = ("gcn", "dmpnn")
SEEDS = (1, 2, 3, 4, 5)
DRAW_SEEDS = (2001, 2002, 2003, 2004, 2005)
BUDGETS = ("32", "128", "full")
METHODS = ("gnn", "feature", "concat", "penalized", "free", "fixed", "gric", "weighted_avg")
POLICIES = ("matched", "tuned")
LAMBDAS = np.array([300., 30., 3., .3, .03])  # Strongest penalty first for ties.
FIXED = 2
WEIGHTS = np.array([i / 20 for i in sorted(range(21), key=lambda i: (abs(i - 10), i))])
IDENTITY = ("Molecule Name", "SMILES")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_arrays(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def source_file(out, url, name, digest=None):
    path = out / "source" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".download")
        urlretrieve(url + name, tmp)
        if digest and sha(tmp) != digest:
            raise ValueError(f"Source checksum mismatch for {name}")
        tmp.replace(path)
    if digest and sha(path) != digest:
        raise ValueError(f"Source checksum mismatch for {name}")
    return path


def canonical(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol and mol.GetNumAtoms() else None


def scaffold(smiles):
    return MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles, includeChirality=False) or "acyclic:" + smiles


def transform(endpoint, values):
    values = np.asarray(values, dtype=np.float64)
    return values if endpoint == "logd" else np.log10(1 + np.maximum(values, 0))


def clip(endpoint, predictions):
    return predictions if endpoint == "logd" else np.maximum(predictions, 0)


def reference_molecules(raw_dir: Path | None = None):
    from _external_datasets import (
        MOLECULENET_BASE_URL as CLS_URL,
        MOLECULENET_SOURCES as CLS_SOURCES,
        REGRESSION_SOURCES as REG_FILES,
        fetch_verified_file as ext_source_file,
    )
    from recap.paths import DATA_ROOT

    rdir = raw_dir or (DATA_ROOT / "external_reference_cache")
    rdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in ADMET_DATASETS:
        for file in ("train_val.csv", "test.csv"):
            path = DATA_ROOT / "tdc/admet_group" / name / file
            columns = pd.read_csv(path, nrows=0).columns
            paths.append(("tdc", path, "Drug" if "Drug" in columns else "SMILES"))
    paths.append(("biogen", ext_source_file(rdir, *REG_FILES["biogen"]), "SMILES"))
    paths.append(("asap", ext_source_file(rdir, *REG_FILES["asap"]), "CXSMILES"))
    for cls_name, (fname, s_col, _, digest) in CLS_SOURCES.items():
        p_cls = ext_source_file(rdir, fname, CLS_URL + fname, digest)
        paths.append(("moleculenet", p_cls, s_col))
    sources = {}
    overlap = {name: set() for name, _, _ in paths}
    for name, path, column in paths:
        sources[path.name] = sha(path)
        drugs = pd.read_csv(path, usecols=[column])[column].dropna().unique()
        overlap[name].update(filter(None, map(canonical, drugs)))
    return overlap, sources


def prepare(out):
    if (out / "plan.json").exists():
        raise FileExistsError("A frozen plan already exists")
    train_path = source_file(out, RELEASE, TRAIN_FILE, TRAIN_SHA)
    blind_path = source_file(out, BLIND, BLIND_FILE, BLIND_SHA)
    train = pd.read_csv(train_path)
    test = pd.read_csv(blind_path, dtype=str)
    if list(test.columns) != list(IDENTITY) or test[IDENTITY[0]].duplicated().any():
        raise ValueError("Expected only test identity and structure with unique IDs")
    test["drug"] = test["SMILES"].map(canonical)
    train["drug"] = train["SMILES"].map(canonical)
    if test.drug.isna().any():
        raise ValueError("Invalid test structure")
    test["scaffold"] = test.drug.map(scaffold)
    overlap, reference_sources = reference_molecules()
    for name, values in overlap.items():
        test["prior_" + name] = test.drug.isin(values)
    test["novel"] = ~test[list("prior_" + name for name in overlap)].any(axis=1)
    test.to_csv(out / "test_structures.csv", index=False)
    shared = set(train.drug) & set(test.drug)
    train = train.loc[~train.drug.isin(shared)].dropna(subset=["drug"])

    plan = {"sources": {TRAIN_FILE: TRAIN_SHA, BLIND_FILE: BLIND_SHA},
            "references": reference_sources, "test_sha256": sha(out / "test_structures.csv"),
            "test_count": len(test), "novel_count": int(test.novel.sum()),
            "overlap_counts": {name: int(test["prior_" + name].sum()) for name in overlap},
            "train_test_canonical_shared_removed": len(shared), "endpoints": {},
            "methods": METHODS, "policies": POLICIES, "architectures": ARCHITECTURES, "seeds": SEEDS,
            "code": {str(path.relative_to(ROOT)): sha(path) for path in
                     [Path(__file__), *sorted((ROOT / "src/recap").rglob("*.py"))]}}
    for endpoint, column in ENDPOINTS.items():
        values = pd.to_numeric(train[column], errors="coerce")
        labeled = train.loc[np.isfinite(values), ["drug"]].assign(y=transform(endpoint, values[np.isfinite(values)]))
        frame = labeled.groupby("drug", as_index=False).y.median()
        order = np.random.default_rng(1729).permutation(len(frame))
        base, adaptation = np.split(order, [int(.7 * len(order))])
        fit, valid = np.split(base, [int(.85 * len(base))])
        if len(adaptation) < 32 or len(fit) < 20 or len(valid) < 3:
            raise ValueError(f"Insufficient earlier labels for {endpoint}")
        frame["role"] = "adaptation"
        frame.loc[fit, "role"] = "fit"
        frame.loc[valid, "role"] = "valid"
        path = out / f"{endpoint}_earlier.csv"
        frame.to_csv(path, index=False)
        denom = np.abs(frame.y.iloc[base] - frame.y.iloc[base].median()).mean()
        cases = []
        for draw in DRAW_SEEDS:
            permutation = np.random.default_rng(draw).permutation(len(adaptation))
            for budget in (32, 128):
                if budget < len(adaptation):
                    cases.append({"budget": str(budget), "draw": draw, "positions": permutation[:budget].tolist()})
        cases.append({"budget": "full", "draw": 0, "positions": list(range(len(adaptation)))})
        plan["endpoints"][endpoint] = {"sha256": sha(path), "learn": len(fit), "validate": len(valid),
                                      "adaptation": len(adaptation), "scale": float(denom), "cases": cases}
        print(endpoint, "fit", len(fit), "valid", len(valid), "adaptation", len(adaptation), flush=True)
    write_json(out / "plan.json", plan)
    print("Prepared label-free test", len(test), "of which novel", test.novel.sum(), flush=True)


def get_plan(out, check_code=True, check_earlier=True):
    plan = json.loads((out / "plan.json").read_text())
    if check_code:
        legacy_map = {
            "Revision/phase_1/anchor_label_budget_20261119/run.py": ROOT / "reproduce/engines/expansionrx_run.py",
            "Revision/phase_1/anchor_label_budget_20261119/PROTOCOL.md": ROOT / "reproduce/engines/EXPANSIONRX_PROTOCOL.md",
        }
        for name, digest in plan["code"].items():
            if name in ("scripts/Revision_expansionrx.py", "scripts/reproduce_tabS18_expansionrx.py"):
                continue
            target = (ROOT / name) if (ROOT / name).exists() else legacy_map.get(name, ROOT / name)
            if sha(target) != digest:
                raise ValueError(f"Frozen source changed: {name}")
    if sha(out / "test_structures.csv") != plan["test_sha256"]:
        raise ValueError("Frozen test identities changed")
    for endpoint, meta in plan["endpoints"].items():
        earlier_path = out / f"{endpoint}_earlier.csv"
        if check_earlier or earlier_path.exists():
            if sha(earlier_path) != meta["sha256"]:
                raise ValueError(f"Frozen earlier rows changed: {endpoint}")
    return plan


def cells(plan):
    return itertools.product(plan["endpoints"], ARCHITECTURES, SEEDS)


def cell_path(out, stage, endpoint, architecture, seed):
    return out / stage / f"{endpoint}_{architecture}_{seed}.npz"


def trained_arrays(out, plan, shard, shards, device):
    import torch
    from recap.encoders import gnn

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    test = pd.read_csv(out / "test_structures.csv")
    plan_digest = sha(out / "plan.json")
    active_endpoint = None
    for i, (endpoint, architecture, seed) in enumerate(cells(plan)):
        if i % shards != shard:
            continue
        path = cell_path(out, "backbone", endpoint, architecture, seed)
        marker = path.with_suffix(".json")
        if marker.exists():
            verify_done(path, plan_digest)
            continue
        if endpoint != active_endpoint:
            earlier = pd.read_csv(out / f"{endpoint}_earlier.csv")
            fit = np.flatnonzero(earlier.role == "fit")
            valid = np.flatnonzero(earlier.role == "valid")
            location = float(earlier.y.iloc[fit].mean())
            scale = float(earlier.y.iloc[fit].std(ddof=0))
            if scale <= 0:
                raise ValueError(f"Degenerate GNN targets: {endpoint}")
            drugs = [*earlier.drug, *test.drug]
            targets = np.zeros(len(drugs), dtype=float)
            permitted = np.r_[fit, valid]
            targets[permitted] = (earlier.y.iloc[permitted].to_numpy() - location) / scale
            graphs = [gnn._mol_to_graph(d, t) for d, t in zip(drugs, targets)]
            active_endpoint = endpoint
        started = time.perf_counter()
        torch.manual_seed(seed)
        config = gnn.GnnConfig(dataset=endpoint, architecture=architecture, seed=seed, epochs=100,
                               patience=15, early_stop=True, device=device)
        model = gnn._fit_model(graphs, fit, config, "regression", val_indices=valid)
        rows = np.arange(len(graphs))
        p = gnn._predict(model, graphs, rows, config, "regression").astype(np.float64) * scale + location
        h = gnn._embed(model, graphs, rows, config)
        if not np.isfinite(p).all() or not np.isfinite(h).all():
            raise ValueError(f"Nonfinite frozen GNN outputs: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        weights = path.with_suffix(".pt")
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, weights)
        save_arrays(path, p=p, h=h)
        write_json(marker, {"plan": plan_digest, "sha256": sha(path), "weights": sha(weights),
                            "target_mean": location, "target_sd": scale, "torch": torch.__version__,
                            "device": torch.cuda.get_device_name() if device.startswith("cuda") else "cpu",
                            "fit_indices": fit.tolist(), "valid_indices": valid.tolist(),
                            "valid_mse": float(np.mean((p[valid] - earlier.y.iloc[valid]) ** 2)),
                            "seconds": time.perf_counter() - started})
        print("backbone", endpoint, architecture, seed, round(time.perf_counter() - started, 1), "s", flush=True)


def verify_done(path, plan_digest):
    marker = json.loads(path.with_suffix(".json").read_text())
    if marker["plan"] != plan_digest or marker["sha256"] != sha(path):
        raise ValueError(f"Stale completion marker: {path}")
    return marker


def ridge_terms(kernel, fit, to, y, p, p_scale, lambdas):
    """Ridge fits to y and p and the Schur-complement prediction coefficients."""
    train = kernel[np.ix_(fit, fit)]
    cross = kernel[np.ix_(to, fit)]
    mean = train.mean(axis=0)
    centered = train - mean - mean[:, None] + mean.mean()
    cross = cross - mean - cross.mean(axis=1, keepdims=True) + mean.mean()
    eig, vec = eigh(centered, check_finite=False, driver="evd")
    values = np.column_stack([y[fit], p[fit]])
    response_mean = values.mean(axis=0)
    yy, pp = (vec.T @ (values - response_mean)).T
    projected = cross @ vec
    inverse = 1 / (np.maximum(eig, 0)[None, :] + len(fit) * lambdas[:, None])
    ridge_y = (inverse * yy) @ projected.T + response_mean[0]
    ridge_p = (inverse * pp) @ projected.T + response_mean[1]
    numerator = inverse @ (yy * pp)
    denominator = inverse @ (pp * pp)
    free = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    penalized = np.divide(numerator, denominator + p_scale**2, out=np.zeros_like(numerator),
                          where=denominator + p_scale**2 > 0)
    if np.ptp(p[fit]) <= 1e-12:
        free.fill(0)
        penalized.fill(0)
    return ridge_y, p[to] - ridge_p, penalized, free


def readout_paths(manual, joint, fit, to, y, p, p_scale, lambdas):
    m, d_m, _, _ = ridge_terms(manual, fit, to, y, p, p_scale, lambdas)
    x, d_x, shrunk, free = ridge_terms(joint, fit, to, y, p, p_scale, lambdas)
    preds = np.stack([np.broadcast_to(p[to], x.shape), m, x, x + shrunk[:, None] * d_x,
                      x + free[:, None] * d_x, x + d_x, m + d_m], axis=1)
    avg = (p[to] * WEIGHTS[:, None] + m[:, None, :] * (1 - WEIGHTS[:, None]))
    return preds, avg, np.column_stack([shrunk, free])


def correction_case(endpoint, manual, joint, y, p, p_scale, rows, test):
    metrics = np.zeros((len(LAMBDAS), len(METHODS) - 1))
    avg_metrics = np.zeros((len(LAMBDAS), len(WEIGHTS)))
    for f, v in KFold(n_splits=3, shuffle=True, random_state=9173).split(rows):
        calibration_rows = rows[v]
        pred, avg, _ = readout_paths(manual, joint, rows[f], calibration_rows, y, p, p_scale, LAMBDAS)
        metrics += np.abs(clip(endpoint, pred) - y[calibration_rows]).sum(axis=-1)
        avg_metrics += np.abs(clip(endpoint, avg) - y[calibration_rows]).sum(axis=-1)
    tuned = metrics.argmin(axis=0)
    tuned_alpha, tuned_weight = np.unravel_index(avg_metrics.argmin(), avg_metrics.shape)
    fixed_weight = avg_metrics[FIXED].argmin()

    preds, avg, slopes = readout_paths(manual, joint, rows, test, y, p, p_scale, LAMBDAS)
    fixed_preds = np.vstack([preds[FIXED], avg[FIXED, fixed_weight]])
    tuned_preds = np.vstack([preds[tuned, np.arange(len(tuned))], avg[tuned_alpha, tuned_weight]])
    choices = {"n": len(rows), "matched_lambda": LAMBDAS[FIXED],
               "matched_gnn_weight": WEIGHTS[fixed_weight], "matched_p_slopes": slopes[FIXED].tolist(),
               "tuned_lambda": dict(zip(METHODS, LAMBDAS[np.r_[tuned, tuned_alpha]].tolist())),
               "tuned_gnn_weight": WEIGHTS[tuned_weight],
               "tuned_p_slopes": [float(slopes[tuned[3], 0]), float(slopes[tuned[4], 1])]}
    return clip(endpoint, np.stack([fixed_preds, tuned_preds])), choices


def molecular_features(out, test):
    path = out / "features.npz"
    if path.with_suffix(".json").exists():
        verify_done(path, sha(out / "plan.json"))
        return
    drugs = sorted(set(test.drug).union(*(set(pd.read_csv(out / f"{e}_earlier.csv").drug) for e in ENDPOINTS)))
    mols = [Chem.MolFromSmiles(drug) for drug in drugs]
    features = np.concatenate([np.stack([family_fn(name)(mol) for mol in mols])
                               for name in block_families("all")], axis=1).astype(np.float32)
    if features.shape != (len(drugs), 2738):
        raise ValueError(f"Unexpected molecular feature matrix: {features.shape}")
    save_arrays(path, drugs=np.asarray(drugs), features=features)
    write_json(path.with_suffix(".json"), {"plan": sha(out / "plan.json"), "sha256": sha(path)})


def predictions(out, plan, shard, shards):
    plan_digest = sha(out / "plan.json")
    test_frame = pd.read_csv(out / "test_structures.csv")
    verify_done(out / "features.npz", plan_digest)
    with np.load(out / "features.npz") as data:
        features = pd.DataFrame(data["features"], index=data["drugs"])
    for i, (endpoint, info) in enumerate(plan["endpoints"].items()):
        if i % shards != shard:
            continue
        earlier = pd.read_csv(out / f"{endpoint}_earlier.csv")
        adaptation = np.flatnonzero(earlier.role == "adaptation")
        base = np.r_[earlier.role.to_numpy() != "adaptation", np.zeros(len(test_frame), dtype=bool)]
        use = np.r_[adaptation, np.arange(len(earlier), len(earlier) + len(test_frame))]
        test = np.arange(len(adaptation), len(use))
        y = earlier.y.to_numpy()[adaptation]
        m = preprocess_manual(features.loc[[*earlier.drug, *test_frame.drug]].to_numpy(), base)[use].astype(float)
        manual = m @ m[:len(adaptation)].T
        for architecture, seed in itertools.product(ARCHITECTURES, SEEDS):
            path = cell_path(out, "predictions", endpoint, architecture, seed)
            if path.with_suffix(".json").exists():
                verify_done(path, plan_digest)
                continue
            started = time.perf_counter()
            backbone = cell_path(out, "backbone", endpoint, architecture, seed)
            record = verify_done(backbone, plan_digest)
            with np.load(backbone) as network:
                h = preprocess_encoder(network["h"], base)[use].astype(float)
                p = network["p"][use]
                p_scale = network["p"][base].std()
            joint = manual + h @ h[:len(adaptation)].T
            all_preds, all_choices = [], []
            for case in info["cases"]:
                pred, choices = correction_case(endpoint, manual, joint, y, p, p_scale,
                                                np.asarray(case["positions"]), test)
                all_preds.append(pred)
                all_choices.append(dict(choices, budget=case["budget"], draw=case["draw"]))
            values = np.stack(all_preds, axis=1)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite predictions: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            save_arrays(path, predictions=values, test_id=test_frame[IDENTITY[0]].to_numpy(dtype=str))
            write_json(path.with_suffix(".json"), {"plan": plan_digest, "sha256": sha(path),
                                                   "backbone": record["sha256"], "choices": all_choices})
            print("predictions", endpoint, architecture, seed, round(time.perf_counter() - started, 1), "s", flush=True)


def self_test():
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(77)
    fit, test = np.arange(24), np.arange(24, 55)
    m, h, y, p = (rng.normal(size=s) for s in [(55, 31), (55, 8), 55, 55])
    x = np.column_stack([m, h])
    maximum = 0.
    for prediction in (p, np.full_like(p, 2.)):
        sd = p.std()
        paths, _, _ = readout_paths(m @ m[:len(fit)].T, x @ x[:len(fit)].T, fit, test, y, prediction, sd, LAMBDAS)
        for i, lam in enumerate(LAMBDAS):
            ridge = Ridge(alpha=len(fit) * lam)
            manual, concat = [ridge.fit(Z[fit], y[fit]).predict(Z[test]) for Z in (m, x)]
            penal_x = np.column_stack([x, prediction / sd])
            penal = ridge.fit(penal_x[fit], y[fit]).predict(penal_x[test])
            # Residualize x and y against the unpenalized p and intercept before ridge.
            unpen = np.column_stack([np.ones(len(y)), prediction])
            projection = np.linalg.pinv(unpen[fit])
            z = x - unpen @ (projection @ x[fit])
            r = y - unpen @ (projection @ y[fit])
            free = Ridge(alpha=len(fit) * lam, fit_intercept=False).fit(z[fit], r[fit]).predict(z[test])
            free += unpen[test] @ (projection @ y[fit])
            fixed, gric = [prediction[test] + ridge.fit(Z[fit], (y - prediction)[fit]).predict(Z[test])
                           for Z in (x, m)]
            expected = np.stack([prediction[test], manual, concat, penal, free, fixed, gric])
            maximum = max(maximum, float(np.max(np.abs(expected - paths[i]))))
    if maximum > 1e-9:
        raise ValueError(f"Matched readouts disagree with reference fits by {maximum}")
    print(f"Readout reference check passed: maximum error {maximum:.3g}")



# --- Scoring stage (sealed temporal test evaluation) ---
"""Seal all predictions, then score the ExpansionRx temporal test."""

from collections import defaultdict
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


RESAMPLES = 2000
METHOD = {name: i for i, name in enumerate(METHODS)}


def seal_predictions(out, plan, test):
    """Bind the scoring code and complete prediction cohort before opening labels."""
    plan_digest = sha(out / "plan.json")
    path = out / "prediction_seal.json"
    full_workspace = (out / "backbone").is_dir() and all((out / f"{ep}_earlier.csv").exists() for ep in plan["endpoints"])
    if path.exists() and not full_workspace:
        previous = json.loads(path.read_text())
        if previous.get("plan") != plan_digest:
            raise ValueError("Staged plan.json differs from prediction_seal.json")
        expected = {}
        for endpoint, architecture, seed in cells(plan):
            prediction = cell_path(out, "predictions", endpoint, architecture, seed)
            cases = plan["endpoints"][endpoint]["cases"]
            with np.load(prediction, allow_pickle=False) as bundle:
                values = bundle["predictions"]
                expected_shape = (len(POLICIES), len(cases), len(METHODS), len(test))
                if values.shape != expected_shape or not np.isfinite(values).all():
                    raise ValueError(f"Incomplete predictions: {prediction}")
                if not np.array_equal(bundle["test_id"], test[IDENTITY[0]].to_numpy(dtype=str)):
                    raise ValueError(f"Test structures do not align with predictions: {prediction}")
            expected[prediction.name] = sha(prediction)
        if expected != {name: keys["prediction"] for name, keys in previous["cells"].items()}:
            raise ValueError("Staged predictions differ from prediction_seal.json")
        print("Verified", len(expected), "sealed prediction sets from public replay bundle", flush=True)
        return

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
    if path.exists():
        previous = json.loads(path.read_text())
        previous.pop("locked_utc", None)
        if previous.get("plan") != seal["plan"] or previous.get("cells") != seal["cells"]:
            raise ValueError("The locked predictions or plan changed")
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
        result[budget, "gric_vs_feature"] = feature - gric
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


def write_table_s18_summary(out, macro_df, scores_df, effects_df, coverage_df):
    """Write the exact Table S18 summary rows from the scored ExpansionRx tables."""
    elig = set(coverage_df[(coverage_df["subset"] == "primary") & (coverage_df["eligible_macro"])]["endpoint"])
    ex_sub = macro_df[(macro_df["subset"] == "primary") & (macro_df["architecture"] == "both")]
    piv = scores_df[(scores_df["subset"] == "primary") & (scores_df["endpoint"].isin(elig))].pivot_table(
        index=["policy", "budget", "endpoint", "architecture"], columns="method", values="mae"
    )

    def fmt_cell(pol, bud, c_name, ml, mr):
        r = ex_sub[(ex_sub["policy"] == pol) & (ex_sub["budget"] == str(bud)) & (ex_sub["contrast"] == c_name)].iloc[0]
        sp = piv.loc[(pol, str(bud))]
        wins = int((sp[ml] < sp[mr] - 1e-12).sum())
        return f"{100*r['effect']:+.2f} [{100*r['lower_95']:+.2f}, {100*r['upper_95']:+.2f}] ({wins}/{len(sp)})"

    rows = []
    specs = [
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
    ]
    for label, pol, c_name, ml, mr in specs:
        pol_lbl = "lambda_tilde=3" if pol == "matched" else "CV"
        rows.append({
            "contrast": label,
            "policy": pol_lbl,
            "C_32": fmt_cell(pol, "32", c_name, ml, mr),
            "C_128": fmt_cell(pol, "128", c_name, ml, mr),
            "Full": fmt_cell(pol, "full", c_name, ml, mr),
            "C_32_minus_Full": "",
        })
    for pol, pol_lbl in (("matched", "lambda_tilde=3"), ("tuned", "CV")):
        r_int = ex_sub[(ex_sub["policy"] == pol) & (ex_sub["budget"] == "32_minus_full") & (ex_sub["contrast"] == "fixed_vs_free")].iloc[0]
        e_int = effects_df[
            (effects_df["subset"] == "primary")
            & (effects_df["endpoint"].isin(elig))
            & (effects_df["policy"] == pol)
            & (effects_df["budget"] == "32_minus_full")
            & (effects_df["contrast"] == "fixed_vs_free")
        ]
        w_int = int((e_int["effect"] > 1e-12).sum())
        rows.append({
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
        rows.append({
            "contrast": "GRiC beats both GNN and Feat",
            "policy": pol_lbl,
            **cell_map,
            "C_32_minus_Full": "",
        })
    pd.DataFrame(rows).to_csv(out / "table_s18_summary.csv", index=False)


def score(out, plan):
    self_test()
    test = pd.read_csv(out / "test_structures.csv")
    seal_predictions(out, plan, test)
    label_path = source_file(out, RELEASE, TEST_FILE)
    if (out / "label_sha256.txt").exists():
        if sha(label_path) != (out / "label_sha256.txt").read_text().strip():
            raise ValueError("Official labels differ from label_sha256.txt")
    labels = pd.read_csv(label_path)
    if len(labels) != len(test) or labels[IDENTITY[0]].duplicated().any():
        raise ValueError("Official labeled test does not match the blinded cohort size")
    labels = labels.set_index(IDENTITY[0]).reindex(test[IDENTITY[0]])
    if not np.array_equal(labels[IDENTITY[1]].to_numpy(), test[IDENTITY[1]].to_numpy()):
        raise ValueError("Official test labels and original blinded structures disagree")
    macro = summarize(out, plan, test, labels)
    write_table_s18_summary(
        out,
        macro,
        pd.read_csv(out / "scores.csv"),
        pd.read_csv(out / "effects.csv"),
        pd.read_csv(out / "coverage.csv"),
    )
    evaluation = dict(judge(macro), scored_utc=datetime.now(timezone.utc).isoformat(),
                      label_sha256=sha(label_path), prediction_seal_sha256=sha(out / "prediction_seal.json"),
                      full_official_is_identical_to_primary=bool(test.novel.all()))
    write_json(out / "evaluation.json", evaluation)
    print(json.dumps(evaluation, indent=2), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["self-test", "prepare", "features", "backbone", "predict", "score"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/revision_expansionrx")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Require 0 <= shard < shards")
    RDLogger.DisableLog("rdApp.warning")
    if args.stage == "self-test":
        self_test()
        return
    if args.stage == "prepare":
        prepare(args.output)
        return
    plan = get_plan(args.output, check_code=(args.stage != "score"), check_earlier=(args.stage != "score"))
    if args.stage == "features":
        molecular_features(args.output, pd.read_csv(args.output / "test_structures.csv"))
    elif args.stage == "backbone":
        trained_arrays(args.output, plan, args.shard, args.shards, args.device)
    elif args.stage == "predict":
        predictions(args.output, plan, args.shard, args.shards)
    else:
        score(args.output, plan)


if __name__ == "__main__":
    main()
