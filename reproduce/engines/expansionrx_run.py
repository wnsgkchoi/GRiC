"""Run the locked ExpansionRx fixed-prediction label-budget experiment."""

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
ROOT = HERE.parents[2]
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


def reference_molecules():
    paths = []
    for name in ADMET_DATASETS:
        for file in ("train_val.csv", "test.csv"):
            path = ROOT / "data/tdc/admet_group" / name / file
            columns = pd.read_csv(path, nrows=0).columns
            paths.append(("tdc", path, "Drug" if "Drug" in columns else "SMILES"))
    prior = HERE.parent / "research_auto12h_20261110_0030/sources"
    paths += [("biogen", prior / "biogen_3521.csv", "SMILES"), ("asap", prior / "asap_ADMET.csv", "CXSMILES")]
    paths += [("biogen", path, "smiles") for path in sorted((prior / "biogen_published_splits").glob("ADME_*.csv"))]
    paths += [("moleculenet", path, "drug") for path in sorted(
        (HERE.parent / "results/external_classification_budgets").glob("*_split.csv"))]
    paths.append(("moleculenet", HERE.parent / "results/e4/manifests/freesolv_seed001.csv", "drug"))
    sources = {}
    overlap = {name: set() for name, _, _ in paths}
    for name, path, column in paths:
        sources[str(path.relative_to(ROOT))] = sha(path)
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
                     [Path(__file__), HERE / "PROTOCOL.md", *sorted((ROOT / "src/recap").rglob("*.py"))]}}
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


def get_plan(out):
    plan = json.loads((out / "plan.json").read_text())
    for name, digest in plan["code"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Frozen source changed: {name}")
    if sha(out / "test_structures.csv") != plan["test_sha256"]:
        raise ValueError("Frozen test identities changed")
    for endpoint, meta in plan["endpoints"].items():
        if sha(out / f"{endpoint}_earlier.csv") != meta["sha256"]:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["self-test", "prepare", "features", "backbone", "predict", "score"])
    parser.add_argument("--output", type=Path, default=HERE / "results")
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
    plan = get_plan(args.output)
    if args.stage == "features":
        molecular_features(args.output, pd.read_csv(args.output / "test_structures.csv"))
    elif args.stage == "backbone":
        trained_arrays(args.output, plan, args.shard, args.shards, args.device)
    elif args.stage == "predict":
        predictions(args.output, plan, args.shard, args.shards)
    else:
        from score import score

        score(args.output, plan)


if __name__ == "__main__":
    main()
