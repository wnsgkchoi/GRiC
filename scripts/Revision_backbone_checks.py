"""Refit the published corrections on official FH-GNN and GROVER graph outputs.

fh: --bank/ENDPOINT/seed_NNN/predictions.npz contains source, source_row_id,
split, y, final_pred and oof_pred aligned to the regular 22-endpoint TDC
split/feature cache. The four supported endpoint names are fixed below.

grover: --assays/ASSAY.npz contains x, y, canonical in original row order;
--bank/MODEL/ASSAY/seed_NNN contains predictions.npz (pred__A0__native) and
oof_assembly.npz (fr, q, coverage). --test-dir has the same per-cell layout
with predictions.npz (test_indices, canonical, y). --jobs is the per-fit CSV
with base, assay, seed, kind, fold, status, audited, exit_code and
training_validation_seconds, or the jobs directory from Revision_train_grover.py.
Use Revision_train_fh.py and Revision_train_grover.py to generate the inputs.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from recap.correction.residual import apply_additive
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.eval.metrics import score_metric
from recap.preprocess.manual import ManualPreprocessor


FH = ("ames", "cyp2c9_substrate_carbonmangels", "half_life_obach", "vdss_lombardo")
ASSAYS = ("HLM", "MDR1_ER", "Sol", "hPPB", "rPPB", "RLM")
MODELS = ("grover_graph", "grover_fusion")


def fh_scores(args):
    rows = []
    for dataset in FH:
        metric, task = metric_and_task(dataset)
        for seed in range(1, 6):
            split = load_split(dataset, seed)
            y = load_labels(dataset, split)
            with np.load(args.bank/dataset/f"seed_{seed:03d}"/"predictions.npz", allow_pickle=False) as a:
                for name in ("source", "source_row_id", "split"):
                    np.testing.assert_array_equal(a[name], split[name].to_numpy())
                np.testing.assert_array_equal(a["y"], y)
                p, q = a["final_pred"], a["oof_pred"]
            fit = split["split"].isin(["train", "valid"]).to_numpy()
            test = split["split"].eq("test").to_numpy()
            raw = load_features("all", dataset, split)[0]
            x = ManualPreprocessor().fit(raw[fit]).transform(raw)
            if task == "classification":
                p, q = np.clip(p, 1e-6, 1-1e-6), np.clip(q, 1e-6, 1-1e-6)
            model = Ridge(alpha=3000.).fit(x[fit], y[fit].astype(float)-q[fit].astype(float))
            corrected = apply_additive(p[test], model.predict(x[test]).astype(np.float32), 1., task)
            for variant, values in (("base", p[test]), ("oof", corrected)):
                rows.append((dataset, seed, variant, metric, score_metric(y[test], values, metric)))
    return pd.DataFrame(rows, columns=["dataset", "seed", "method", "metric", "value"])


def pooled_time(jobs, model, assay):
    times = jobs[(jobs.base==model) & (jobs.assay==assay) & jobs.kind.isin(["repeat_FR","oof"])]
    if (not times.status.eq("complete").all() or not times.exit_code.eq(0).all()
            or not times.audited.eq(True).all() or not times.training_validation_seconds.gt(0).all()):
        raise ValueError(f"Incomplete timing data for {model}/{assay}")
    for seed in range(1, 6):
        records = times[times.seed==seed]
        folds = records[records.kind=="oof"]
        if len(records)!=4 or sorted(folds.fold)!=[0,1,2] or records.kind.eq("repeat_FR").sum()!=1:
            raise ValueError(f"Missing or duplicate GROVER jobs for seed {seed}")
    return times.training_validation_seconds.sum() / times.loc[times.kind=="repeat_FR","training_validation_seconds"].sum()


def grover_checks(args):
    rows = []
    if args.jobs.is_dir():
        files = sorted(args.jobs.glob("*/*/seed_*/times.csv"))
        if not files:
            raise ValueError(f"No GROVER timing jobs found in {args.jobs}")
        jobs = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    else:
        jobs = pd.read_csv(args.jobs)
    for model in MODELS:
        for assay in ASSAYS:
            with np.load(args.assays/f"{assay}.npz", allow_pickle=False) as a:
                raw, y, ids = a["x"], a["y"], a["canonical"]
            losses, test_order = [], None
            for seed in range(1,6):
                key = Path(model)/assay/f"seed_{seed:03d}"
                with np.load(args.bank/key/"oof_assembly.npz", allow_pickle=False) as a:
                    fit, q = a["fr"], a["q"]
                    np.testing.assert_array_equal(np.sort(fit), np.flatnonzero(a["coverage"]==1))
                with np.load(args.bank/key/"predictions.npz", allow_pickle=False) as a:
                    p = a["pred__A0__native"]
                with np.load(args.test_dir/key/"predictions.npz", allow_pickle=False) as a:
                    test = a["test_indices"]
                    np.testing.assert_array_equal(a["canonical"], ids[test])
                    np.testing.assert_array_equal(a["y"], y[test])
                if np.intersect1d(fit,test).size:
                    raise ValueError("Fitting and test rows overlap")
                if test_order is not None:
                    np.testing.assert_array_equal(test_order,test)
                test_order = test
                x = ManualPreprocessor().fit(raw[fit]).transform(raw).astype(np.float64)
                targets = np.column_stack([y[fit]-p[fit], y[fit]-q[fit]])
                corrections = Ridge(alpha=3000., solver="cholesky").fit(x[fit],targets).predict(x[test])
                losses.append(np.abs((p[test]-y[test])[:,None]+corrections))
            by_molecule = np.mean(losses, axis=0)
            centers = by_molecule.mean(axis=0)
            _, cluster = np.unique(ids[test_order],return_inverse=True)
            counts = np.bincount(cluster)
            draws = np.random.RandomState(20261115).multinomial(len(counts),np.ones(len(counts))/len(counts),size=2000)
            sums = np.stack([np.bincount(cluster,weights=z) for z in by_molecule.T],axis=1)
            totals = draws @ sums
            low, high = np.percentile(totals[:,1]/totals[:,0]-1, [2.5,97.5])
            rows.append((model,assay,*centers,centers[1]/centers[0]-1,low,high,pooled_time(jobs,model,assay)))
    return pd.DataFrame(rows, columns="base assay is_mae oof_mae relative_mae_change ci_low ci_high training_time_ratio".split())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="study", required=True)
    for name in ["fh", "grover"]:
        arm = sub.add_parser(name)
        arm.add_argument("--bank", type=Path, required=True)
        arm.add_argument("--output", type=Path, required=True)
        if name == "grover":
            arm.add_argument("--assays", type=Path, required=True)
            arm.add_argument("--test-dir", type=Path, required=True)
            arm.add_argument("--jobs", type=Path, required=True)
    args = parser.parse_args()
    results = fh_scores(args) if args.study=="fh" else grover_checks(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output,index=False)
