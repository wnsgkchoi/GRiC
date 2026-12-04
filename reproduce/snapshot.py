"""Stage only the data and scoring source consumed by the portable replay."""

import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "Revision/phase_1"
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
        dataset, seed = str(rows["dataset"]), int(rows["seed"])
        name = f"{dataset}/seed_{seed:03d}"
        with np.load(PHASE / "results/joint_ensemble_v1" / name / "predictions.npz",
                     allow_pickle=False) as controls:
            test = controls["split"] == "test"
            for key in ("source", "source_row_id", "drug", "y"):
                np.testing.assert_array_equal(rows[key], controls[key][test])
            rows.update({key: value[test] for key, value in predictions(controls).items()})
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


def stage_external(out):
    root = EXTERNAL / "results"
    for entry in read_json(root / "b2_inputs/frozen_plan.json")["entries"]:
        source, assay, seed = entry["source"], entry["assay_id"], entry["seed"]
        folder = root / "b2_scores" / source / assay / f"seed_{seed:03d}"
        with np.load(folder / "predictions.npz", allow_pickle=False) as data:
            test = data["test_indices"]
            np.testing.assert_array_equal(test, entry["test_indices"])
            rows = {key: data[key][test] for key in ("y", "canonical", "tdc_any_overlap")}
            rows.update({key: value[test] for key, value in predictions(data).items()})
        rows.update(source=source, assay=entry["assay"], assay_id=assay, seed=seed, test_indices=test)
        save(out, "b2", f"{source}_{assay}_{seed:03d}", rows)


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
        with np.load(entry["input"], allow_pickle=False) as data:
            canonical = data["canonical"]
            if set(canonical[fit]) & set(canonical[valid]):
                raise ValueError(f"Validation molecules used in fit: {cell}")
            for key in ("canonical", "tdc_overlap", "y"):
                np.testing.assert_array_equal(data[key][test], rows[key])
            if set(canonical[valid]) & set(rows["canonical"][~rows["own_train_overlap"]]):
                raise ValueError(f"Validation molecule missed by overlap mask: {cell}")
            rows.update(valid_y=data["y"][valid], valid_indices=valid, n_fit=len(fit))
        with np.load(GROVER / "results/corrections" / cell, allow_pickle=False) as data:
            rows.update({key: value[test] for key, value in predictions(data).items()})
            valid_methods = ["A0__native", *(f"A0__manual_direct__{p}" for p in PENALTIES)]
            rows.update({f"valid__{method}": data[f"pred__{method}"][valid] for method in valid_methods})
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


STAGE = {"tdc": stage_tdc, "external": stage_external, "grover": stage_grover,
         "expansionrx": stage_expansion}
