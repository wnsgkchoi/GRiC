"""MoleculeNet classification learning curves for GRiC and matched Concat.

Downloads BACE, ClinTox and SIDER or verifies local source files under --raw-dir.
Requires the TDC raw tables for exact-molecule overlap sensitivity. Writes
native AUROC values and paired scaffold-bootstrap differences for 100, 400, and
all fitting molecules at the common penalty and the 3*N sensitivity.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
import torch

from recap.correction.residual import apply_additive, residual_target
from recap.encoders import gnn
from recap.paths import DATA_ROOT, RESULTS_ROOT
from recap.preprocess.manual import preprocess_encoder, preprocess_manual
from Revision_external_common import canonical, feature_matrix, source_file, tdc_identities

DATA_URL = 'https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/'
SOURCES = {
    'bace': ('bace.csv', 'mol', 'Class',
             'f3fb9ce90bada3e2bd6148b0df13f8f8145a357bf87df0dd5b391ede974fc737'),
    'clintox': ('clintox.csv.gz', 'smiles', 'CT_TOX',
                '7324a84a180ad9068d3847677c85d58e8432e82b3ae6ac95cf0e98b3a58d9697'),
    'sider': ('sider.csv.gz', 'smiles', 'Hepatobiliary disorders',
              '4cc7ccb20dded475853c583596e227116c222c6ca7dbb40159bdbe9ee3f099b9'),
}
SEEDS = (1, 2, 3, 4, 5)
BUDGETS = ('100', '400', 'full')
POLICIES = ('sum3000', 'mean3')
METHODS = ('gric', 'gric_oof', 'gnn', 'concat')
BOOTSTRAPS = 1000
OUTER_SEED = 1729


def source_frame(path, dataset):
    _, smiles_column, target_column, _ = SOURCES[dataset]
    raw = pd.read_csv(path, usecols=[smiles_column, target_column])
    candidates = pd.DataFrame({
        'source_row_id': raw.index, 'source': dataset,
        'drug': raw[smiles_column].map(canonical),
        'y': pd.to_numeric(raw[target_column], errors='coerce'),
    })
    valid = candidates.dropna(subset=['drug'])
    valid = valid[valid.y.isin([0, 1])].copy()
    conflicting = valid.groupby('drug').y.nunique().loc[lambda x: x > 1].index
    keep = valid.loc[~valid.drug.isin(conflicting)].drop_duplicates('drug').copy()
    keep['y'] = keep.y.astype(int)
    keep['scaffold'] = [
        MurckoScaffold.MurckoScaffoldSmiles(smiles=drug, includeChirality=False)
        or 'acyclic:' + drug for drug in keep.drug
    ]
    return keep.reset_index(drop=True), {
        'raw': len(raw), 'invalid_structure_or_label': len(raw) - len(valid),
        'conflicting_identities': len(conflicting), 'retained_unique': len(keep),
    }

def nested_order(indices, labels, task, seed):
    """Class-proportional deterministic prefix order, within an original split."""
    rng = np.random.default_rng(seed)
    indices = np.asarray(indices, dtype=int)
    if task != "classification":
        return rng.permutation(indices)
    classes, counts = np.unique(labels[indices], return_counts=True)
    queues = [rng.permutation(indices[labels[indices] == c]) for c in classes]
    used = np.zeros(len(classes), dtype=int)
    order = []
    for k in range(len(indices)):
        deficit = (k + 1) * counts / len(indices) - used
        deficit[used == counts] = -np.inf
        c = int(np.argmax(deficit))
        order.append(int(queues[c][used[c]]))
        used[c] += 1
    return np.asarray(order, dtype=int)

def auc(y, predictions):
    positive = y == 1
    n_pos, n_neg = positive.sum(), (~positive).sum()
    ranks = rankdata(predictions, axis=-1)
    return (ranks[..., positive].sum(axis=-1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

def intervals(y, predictions, scaffold):
    groups = [np.flatnonzero(scaffold == key) for key in sorted(set(scaffold))]
    rng = np.random.default_rng(OUTER_SEED)
    replicates = []
    for _ in range(BOOTSTRAPS):
        draw = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if 0 < y[draw].sum() < len(draw):
            scores = auc(y[draw], predictions[..., draw])
            replicates.append((scores[..., :1] - scores[..., 1:]).mean(axis=1))
    if len(replicates) < .99 * BOOTSTRAPS:
        raise ValueError('Too many single-class scaffold bootstrap draws')
    return np.stack(replicates)


def predict(frame, features, fit, test, dataset, seed, device):
    rows = np.r_[fit, test]
    data = frame.iloc[rows].reset_index(drop=True)
    n = len(fit)
    valid = np.arange(len(rows)) < n
    labels = np.where(valid, data.y, 0).astype(np.float32)
    graphs = [gnn._mol_to_graph(s, y) for s, y in zip(data.drug, labels)]
    config = gnn.GnnConfig(dataset=dataset, seed=seed, epochs=20, device=device)
    indices = np.arange(n)
    torch.manual_seed(seed)
    q = np.zeros(n, dtype=np.float32)
    for train, holdout in gnn._oof_splits(config, data, labels, indices, "classification"):
        model = gnn._fit_model(graphs, train, config, "classification")
        q[holdout] = gnn._predict(model, graphs, holdout, config, "classification")
    model = gnn._fit_model(graphs, indices, config, "classification")
    p = np.clip(gnn._predict(model, graphs, np.arange(len(rows)), config, "classification"), 1e-6, 1-1e-6)
    h = gnn._embed(model, graphs, np.arange(len(rows)), config)
    manual = preprocess_manual(features[rows], valid)
    joint = np.column_stack([preprocess_encoder(h, valid), manual])
    y = labels[:n].astype(np.float64)
    predictions = []
    for alpha in (3000., 3.*n):
        def corrected(base):
            target = residual_target(y, base)
            delta = Ridge(alpha=alpha).fit(manual[:n], target).predict(manual[n:]).astype(np.float32)
            return apply_additive(p[n:], delta, 1., "classification")
        concat = Ridge(alpha=alpha).fit(joint[:n], y).predict(joint[n:]).astype(np.float32)
        predictions.append([corrected(p[:n]), corrected(np.clip(q, 1e-6, 1-1e-6)),
                            p[n:], np.clip(concat, 1e-6, 1-1e-6)])
    return np.asarray(predictions)


def summarize(predictions, frame, dataset, overlap, seeds):
    scores, effects = [], []
    for subset, take in (("all", np.ones(len(frame), dtype=bool)), ("exclude_tdc", ~overlap)):
        y = frame.y.to_numpy()[take]
        values = predictions[..., take]
        obs = auc(y, values)
        delta = obs[..., :1] - obs[..., 1:]
        boot = intervals(y, values, frame.scaffold.to_numpy()[take])
        for b, budget in enumerate(BUDGETS):
            for r, policy in enumerate(POLICIES):
                for i, seed in enumerate(seeds):
                    for j, method in enumerate(METHODS):
                        scores.append((dataset, subset, budget, seed, policy, method, obs[b,i,r,j]))
                for j, comparator in enumerate(METHODS[1:]):
                    contrasts = [(budget, delta[b,:,r,j], boot[:,b,r,j])]
                    if budget != "full":
                        contrasts.append((budget+"-full", delta[b,:,r,j]-delta[-1,:,r,j],
                                          boot[:,b,r,j]-boot[:,-1,r,j]))
                    for label, effect, draws in contrasts:
                        lo, hi = np.quantile(draws, [.025, .975])
                        effects.append((dataset, subset, label, policy, comparator, effect.mean(), lo, hi, len(draws)))
    return (pd.DataFrame(scores, columns="dataset subset budget seed policy method auroc".split()),
            pd.DataFrame(effects, columns="dataset subset budget policy comparator mean ci_lower ci_upper n_bootstrap".split()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=DATA_ROOT/"external_classification")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_ROOT/"revision_external_classification")
    parser.add_argument("--dataset", choices=[*SOURCES, "all"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(2)
    known = tdc_identities()
    for dataset in SOURCES if args.dataset=="all" else [args.dataset]:
        name, _, _, digest = SOURCES[dataset]
        frame, _ = source_frame(source_file(args.raw_dir, name, DATA_URL+name, digest), dataset)
        split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=OUTER_SEED)
        dev, test = next(split.split(frame, groups=frame.scaffold))
        features = feature_matrix(frame.drug)
        per_seed = []
        for seed in args.seeds:
            order = nested_order(dev, frame.y.to_numpy(), "classification", seed)
            per_seed.append([predict(frame, features, order[:int(b)] if b!="full" else order,
                                     test, dataset, seed, args.device) for b in BUDGETS])
        test_frame = frame.iloc[test]
        scores, contrasts = summarize(np.stack(per_seed, axis=1), test_frame, dataset,
                                      test_frame.drug.isin(known).to_numpy(), args.seeds)
        scores.to_csv(args.output_dir/f"{dataset}_scores.csv", index=False)
        contrasts.to_csv(args.output_dir/f"{dataset}_contrasts.csv", index=False)


if __name__ == "__main__":
    main()
