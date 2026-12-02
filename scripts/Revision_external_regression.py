"""Fit/replay Biogen and ASAP regression on the published five assay-specific splits.

Prerequisites: TDC raw tables (for the overlap sensitivity), and internet on
first use or local copies of biogen_3521.csv, asap_ADMET.csv and
asap_exclusions.json under --raw-dir. Each seed fits the final GCN and three
fold models on the supplied fit rows. No model checkpoints are required.
--graph-dir optionally reuses the original graph_arrays.npz per
SOURCE/assay_NN/seed_NNN with dev_indices, test_indices, p_d, q_d and h_d.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
import torch

from recap.encoders import gnn
from recap.paths import DATA_ROOT, RESULTS_ROOT
from recap.preprocess.manual import preprocess_encoder, preprocess_manual
from Revision_external_common import canonical, feature_matrix, source_file, tdc_identities


FILES = {
    "biogen": ("biogen_3521.csv", "https://raw.githubusercontent.com/molecularinformatics/Computational-ADME/b00df003de117ce9e5b381afd886095c5f2af2d5/ADME_public_set_3521.csv", "2cfabc2667740c224487876c33b23124159ef43294e0f9e4d926cb6276c95a3b"),
    "asap": ("asap_ADMET.csv", "https://zenodo.org/records/15582067/files/ADMET.csv?download=1", "3388480e9a312c17c9b621352f9414b0456ac19fc44604570e82a112e2200603"),
    "exclusions": ("asap_exclusions.json", "https://raw.githubusercontent.com/asapdiscovery/asap-polaris-blind-challenge-examples/main/evaluation/data/exclusions/admet.json", "c2ac915f15877ff6f8389a8547e06b2a0762f228d2fec657acffc2fda5dc4b34"),
}


def training_graphs(smiles, y, fit, seed, device):
    """Standardize regression targets separately in each fold, then invert for scoring."""
    graphs = [gnn._mol_to_graph(s, 0.) for s in smiles]
    config = gnn.GnnConfig(dataset="external", seed=seed, device=device, epochs=20)
    rows = np.arange(len(y))
    def run(train, score, final=False):
        mean, scale = y[train].mean(), y[train].std()
        if scale < 1e-8:
            scale = 1.
        for graph in graphs:
            graph.y.zero_()
        for i in train:
            graphs[i].y.fill_((y[i] - mean) / scale)
        torch.manual_seed(seed)
        model = gnn._fit_model(graphs, train, config, "regression")
        pred = gnn._predict(model, graphs, score, config, "regression").astype(float) * scale + mean
        hidden = gnn._embed(model, graphs, score, config) if final else None
        return pred, hidden
    q = np.full(len(y), np.nan)
    for tr, ho in KFold(3, shuffle=True, random_state=seed).split(fit):
        q[fit[ho]], _ = run(fit[tr], fit[ho])
    p, h = run(fit, rows, final=True)
    return p, q, h


def readouts(features, y, fit, test, p, q, hidden):
    allowed = np.isin(np.arange(len(y)), fit)
    x = preprocess_manual(features, allowed)
    joint = np.column_stack([preprocess_encoder(hidden, allowed), x])
    preds = {"gnn": p[test]}
    for name, matrix, target in (("manual", x, y[fit]), ("concat", joint, y[fit]),
                                 ("is", x, y[fit]-p[fit]), ("oof", x, y[fit]-q[fit])):
        fitted = Ridge(alpha=3000.).fit(matrix[fit], target)
        pred = fitted.predict(matrix[test]).astype(float)
        preds[name] = pred + p[test] if name in ("is", "oof") else pred
    return preds


def run(args, source, tdc):
    table = pd.read_csv(source_file(args.raw_dir, *FILES[source]))
    smiles = table["SMILES" if source == "biogen" else "CXSMILES"]
    keys = smiles.map(canonical)
    overlap = keys.isin(tdc).to_numpy()
    assays = list(table.columns[4:]) if source == "biogen" else ["HLM", "KSOL", "LogD", "MDR1-MDCKII", "MLM"]
    features = feature_matrix(smiles)
    if source == "biogen":
        groups = [MurckoScaffold.MurckoScaffoldSmiles(smiles=key, includeChirality=False) or key
                  if key else None for key in keys]
    else:
        exclusions = json.loads(source_file(args.raw_dir, *FILES["exclusions"]).read_text())
    for a, assay in enumerate(assays):
        if args.assay and args.assay != assay:
            continue
        y = table[assay].to_numpy(dtype=float)
        usable = np.isfinite(y) & keys.notna().to_numpy()
        if source == "asap":
            test_frame = table[table.Set == "Test"]
            for item in exclusions.get(assay, []):
                idx = test_frame.iloc[item["idx"]].name
                if keys[idx] != canonical(item["CXSMILES"]):
                    raise ValueError(f"Wrong exclusion identity for {assay} at {idx}")
                usable[idx] = False
            if assay != "LogD":
                y = np.log10(1 + np.maximum(y, 0))
        for seed in args.seeds:
            if source == "biogen":
                heldout = np.array([False if k is None else int(hashlib.sha256(f"{k}:{seed}".encode()).hexdigest(), 16) % 100 < 20 for k in groups])
            else:
                heldout = (table.Set == "Test").to_numpy()
            fit, test = np.flatnonzero(usable & ~heldout), np.flatnonzero(usable & heldout)
            if args.graph_dir:
                file = args.graph_dir / source / f"assay_{a:02d}" / f"seed_{seed:03d}" / "graph_arrays.npz"
                with np.load(file, allow_pickle=False) as array:
                    np.testing.assert_array_equal(array["dev_indices"], fit)
                    np.testing.assert_array_equal(array["test_indices"], test)
                    p, q, h = array["p_d"], array["q_d"], array["h_d"]
            else:
                p, q, h = training_graphs(smiles, y, fit, seed, args.device)
            for method, pred in readouts(features, y, fit, test, p, q, h).items():
                for subset, take in (("official", np.ones(len(test), bool)), ("exclude_tdc_matches", ~overlap[test])):
                    truth, estimate = y[test][take], pred[take]
                    yield dict(source=source, assay=assay, seed=seed, subset=subset, method=method,
                               n_test=len(truth), mae=np.abs(truth-estimate).mean(),
                               rmse=np.sqrt(((truth-estimate)**2).mean()), spearman=spearmanr(truth, estimate).statistic)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=DATA_ROOT/"external_regression")
    parser.add_argument("--graph-dir", type=Path)
    parser.add_argument("--output", type=Path, default=RESULTS_ROOT/"revision_external_regression.csv")
    parser.add_argument("--source", choices=["biogen", "asap", "all"], default="all")
    parser.add_argument("--assay", help="Exact assay column; default includes all 11 properties.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 6)))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    sources = ("biogen", "asap") if args.source == "all" else (args.source,)
    tdc = tdc_identities()
    rows = [row for source in sources for row in run(args, source, tdc)]
    if not rows:
        parser.error("No assay matched the selection.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
