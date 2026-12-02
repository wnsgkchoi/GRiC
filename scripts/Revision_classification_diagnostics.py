"""Quantify probability clipping and retained GCN decisions from matched test predictions.

Input: Revision_matched.py pairs.npz files, one per endpoint and seed. Resample
test scaffold groups jointly across all seeds and methods for the retention CI.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from recap.data.datasets import parse_datasets, parse_seeds
from recap.eval.calibration import brier_score, ece
from recap.eval.metrics import score_metric
from recap.paths import RESULTS_ROOT

# Evaluation order used to generate the bootstrap draws in the reported analysis.
ENDPOINTS = (
    "ames", "bbb_martins", "bioavailability_ma", "cyp3a4_substrate_carbonmangels", "dili",
    "hia_hou", "pgp_broccatelli", "herg", "cyp2c9_veith", "cyp2c9_substrate_carbonmangels",
    "cyp2d6_veith", "cyp2d6_substrate_carbonmangels", "cyp3a4_veith",
)


def scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Cannot obtain a test scaffold from {smiles!r}")
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or "acyclic:" + Chem.MolToSmiles(mol)


def read_predictions(folder, seeds):
    keys = ("source_row_id", "drug", "y", "gnn_only", "manual_tuned", "concat_tuned", "stacking_tuned",
            "residual_is", "residual_fixed", "raw_residual_is", "raw_residual_fixed")
    frames = []
    for seed in seeds:
        with np.load(folder / f"seed_{seed:03d}" / "pairs.npz", allow_pickle=False) as saved:
            frame = pd.DataFrame({key: saved[key] for key in keys}).set_index("source_row_id",
                                                                              verify_integrity=True).sort_index()
        if frames and not frame[["drug", "y"]].equals(frames[0][["drug", "y"]]):
            raise ValueError(f"Test rows or labels differ across seeds in {folder.name}")
        frames.append(frame)
    return frames


def analyze(dataset, frames, seeds, rng, draws):
    y = frames[0].y.to_numpy()
    thresholds = (.3, .5, .7)
    clipping, retention = [], []
    for seed, frame in zip(seeds, frames):
        for method in ("residual_is", "residual_fixed"):
            raw = frame["raw_" + method].to_numpy()
            bounded = frame[method].to_numpy()
            np.testing.assert_allclose(bounded, np.clip(raw, 1e-6, 1 - 1e-6), rtol=0, atol=1e-7)
            clipping.append(dict(dataset=dataset, seed=seed, method=method,
                                 clip_fraction=np.mean((raw < 1e-6) | (raw > 1 - 1e-6)),
                                 delta_auc=score_metric(y, bounded, "roc-auc") - score_metric(y, raw, "roc-auc"),
                                 delta_ap=score_metric(y, bounded, "pr-auc") - score_metric(y, raw, "pr-auc"),
                                 brier=brier_score(y, bounded), brier_gnn=brier_score(y, frame.gnn_only),
                                 ece=ece(y, bounded), ece_gnn=ece(y, frame.gnn_only)))
    mols = frames[0].drug
    scaffolds = mols.map({s: scaffold(s) for s in mols.unique()})
    groups, ix = np.unique(scaffolds.to_numpy(), return_inverse=True)
    n = len(groups)
    boot = rng.multinomial(n, np.full(n, 1 / n), draws)
    scores = {key: np.column_stack([f[key] for f in frames]) for key in
              ("gnn_only", "manual_tuned", "residual_is", "concat_tuned", "stacking_tuned")}
    for threshold in thresholds:
        eligible = ((scores["gnn_only"] >= threshold) == y[:, None]) & (
            (scores["manual_tuned"] >= threshold) != y[:, None])
        counts = np.bincount(ix, weights=eligible.sum(axis=1), minlength=n)
        denom = boot @ counts
        for method in ("residual_is", "concat_tuned", "stacking_tuned"):
            correct = (scores[method] >= threshold) == y[:, None]
            hits = np.bincount(ix, weights=(eligible & correct).sum(axis=1), minlength=n)
            valid = denom > 0
            lo, hi = np.quantile((boot @ hits)[valid] / denom[valid], [.025, .975]) if valid.any() else (np.nan, np.nan)
            retention.append(dict(dataset=dataset, threshold=threshold, method=method,
                                  eligible_seed_rows=int(counts.sum()), retained_seed_rows=int(hits.sum()),
                                  eligible_scaffolds=int((counts > 0).sum()),
                                  fraction=hits.sum() / counts.sum() if counts.sum() else np.nan,
                                  ci_low=lo, ci_high=hi))
    return clipping, retention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", type=Path, required=True)
    parser.add_argument("--datasets", default="all", help="all classification endpoints or a comma-separated subset")
    parser.add_argument("--seeds", type=parse_seeds, default="1:6")
    parser.add_argument("--draws", type=int, default=3000)
    parser.add_argument("--out", type=Path, default=RESULTS_ROOT / "revision" / "classification")
    args = parser.parse_args()
    args.datasets = ENDPOINTS if args.datasets == "all" else parse_datasets(args.datasets)
    if set(args.datasets) - set(ENDPOINTS):
        parser.error("--datasets must contain only classification endpoints")
    if args.draws <= 0:
        parser.error("--draws must be positive")
    rng = np.random.default_rng(20261125)
    clipping, retention = [], []
    for dataset in ENDPOINTS:
        if dataset in args.datasets:
            frames = read_predictions(args.matched / dataset, args.seeds)
            c, r = analyze(dataset, frames, args.seeds, rng, args.draws)
            clipping.extend(c)
            retention.extend(r)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(clipping).to_csv(args.out / "clipping.csv", index=False)
    pd.DataFrame(retention).to_csv(args.out / "retention.csv", index=False)


if __name__ == "__main__":
    main()
