"""Produce official FH-GNN outputs for the four supported TDC add-on assays.

Clone https://github.com/shuoliu0-0/FH-GNN.git and check out
5c2a47bf8c93bb8fd1c533d2c531e08a73b1a6df. Run once per endpoint and
seed 1--5 after preparing the regular TDC splits. The resulting directory
can be passed to Revision_backbone_checks.py fh --bank.
"""
import argparse
from contextlib import contextmanager
import importlib
import io
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from sklearn.model_selection import KFold, StratifiedKFold

from recap.data.loaders import load_labels, load_split, metric_and_task
from Revision_backbone_checks import FH


PIN = "5c2a47bf8c93bb8fd1c533d2c531e08a73b1a6df"
EPOCHS, BATCH_SIZE, LR, FOLDS = 100, 64, 1e-4, 3


def upstream(directory):
    directory = directory.resolve()
    commit = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
    if commit != PIN:
        raise ValueError(f"Expected FH-GNN commit {PIN}, found {commit}")
    for args in (["diff", "--quiet"], ["diff", "--cached", "--quiet"]):
        subprocess.run(["git", "-C", str(directory), *args], check=True)
    sys.path.insert(0, str(directory))
    mods = [importlib.import_module(name) for name in ("featurization", "loader", "fhgnn")]
    if any(Path(mod.__file__).resolve().parent != directory for mod in mods):
        raise ImportError("Loaded a conflicting FH-GNN module")
    return SimpleNamespace(features=mods[0], loader=mods[1], model=mods[2])


@contextmanager
def graph_source(api, graphs):
    """Replace only upstream's author-specific pickle I/O, not graph batching.

    Original BatchMolGraph still assembles every tensor/map. Scope is one process;
    the adapter is intentionally sequential and must not share threads with it.
    """
    with patch.object(api.features, 'open', lambda *_a, **_k: io.BytesIO(), create=True), \
            patch.object(api.features, 'pickle', SimpleNamespace(load=lambda _handle: graphs)):
        yield


def build_graphs(api, smiles):
    graphs = {}
    for row, smi in enumerate(smiles):
        if smi in graphs:
            continue
        try:
            graph = api.loader.HiMolGraph(str(smi))
            if np.asarray(graph.f_atoms).shape != (graph.n_atoms, 89):
                raise ValueError('atom feature shape')
            if np.asarray(graph.f_bonds).shape != (graph.n_bonds, 98):
                raise ValueError('edge feature shape')
            fp = np.asarray(graph.fp_x)
            if fp.shape != (1, 6338) or not np.isfinite(fp).all() or not fp.any():
                raise ValueError('invalid FP or silent all-zero fallback')
            graphs[smi] = graph
        except Exception as exc:
            raise ValueError(f'Official featurizer failed at row {row}, SMILES={smi!r}: {exc}') from exc
    return graphs


def native_targets(labels, task):
    labels = np.asarray(labels, dtype=np.float64)
    if not np.isfinite(labels).all():
        raise ValueError('nonfinite fit labels')
    if task == 'classification':
        if not np.isin(labels, (0, 1)).all():
            raise ValueError('classification labels must be 0/1')
        return 2 * labels - 1
    if task != 'regression':
        raise ValueError('Unsupported task: ' + task)
    return labels


def official_loss(logits, labels_native, task):
    # Exactly upstream single-target objectives, including double classification.
    if task == 'classification':
        return torch.nn.functional.binary_cross_entropy_with_logits(
            logits.double(), (labels_native.double() + 1) / 2)
    return torch.sum((logits - labels_native.double()) ** 2) / len(labels_native)


def make_folds(labels, fit_idx, task, seed):
    fit_idx = np.asarray(fit_idx, dtype=int)
    if len(np.unique(fit_idx)) != len(fit_idx) or len(fit_idx) < FOLDS:
        raise ValueError('OOF requires unique fit indices and at least three rows')
    y = np.asarray(labels)[fit_idx]
    native_targets(y, task)
    if task == 'classification':
        classes, counts = np.unique(y, return_counts=True)
        if len(classes) != 2 or counts.min() < FOLDS:
            raise ValueError('OOF requires >=3 rows of both classes; no fallback')
        splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
    else:
        splitter = KFold(FOLDS, shuffle=True, random_state=seed)
    folds = [(fit_idx[a], fit_idx[b]) for a, b in splitter.split(np.zeros(len(y)), y)]
    if any(len(a) < 2 or np.intersect1d(a, b).size for a, b in folds):
        raise ValueError('Invalid OOF fit/holdout separation')
    if sorted(np.concatenate([b for _, b in folds]).tolist()) != sorted(fit_idx.tolist()):
        raise ValueError('OOF holdouts do not partition fit rows')
    return folds


def batch_indices(indices, shuffle=False, rng=None):
    indices = np.asarray(indices, dtype=int)
    order = rng.permutation(indices) if shuffle else indices
    chunks = [order[i:i + BATCH_SIZE] for i in range(0, len(order), BATCH_SIZE)]
    # PyG MLP's BatchNorm requires >=2 training rows. Keep every label by merging
    # a singleton remainder into its preceding batch (one batch65 instead of64).
    if shuffle and len(chunks) > 1 and len(chunks[-1]) == 1:
        last = chunks.pop()
        chunks[-1] = np.r_[chunks[-1], last]
    return chunks


def new_model(api, device, seed):
    # torch.manual_seed also calls CUDA helpers; the CPU path never does that.
    torch.random.default_generator.manual_seed(seed)
    if torch.device(device).type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    return api.model.FHGNN(data_name='gric_adapter', atom_fdim=89, bond_fdim=98,
                          fp_fdim=6338, hidden_size=512, depth=7,
                          device=torch.device(device), out_dim=1).to(device)


def fit_model(api, smiles, fit_idx, fit_labels, task, device, seed):
    """Only this model's allowed labels are accepted; no held-out y argument."""
    fit_idx = np.asarray(fit_idx, dtype=int)
    if len(fit_idx) < 2 or len(fit_labels) != len(fit_idx):
        raise ValueError('fit indices/labels must align and contain >=2 rows')
    targets = native_targets(fit_labels, task)
    lookup = {int(row): pos for pos, row in enumerate(fit_idx)}
    model = new_model(api, device, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng(seed)
    for _epoch in range(EPOCHS):
        model.train()
        for idx in batch_indices(fit_idx, shuffle=True, rng=rng):
            batch = SimpleNamespace(smi=[[str(smiles[i])] for i in idx])
            y = torch.tensor(targets[[lookup[int(i)] for i in idx]], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = official_loss(model(batch).reshape(-1), y, task)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite FH-GNN training loss')
            loss.backward()
            optimizer.step()
    return model


@torch.no_grad()
def predict(model, smiles, indices, task):
    model.eval()
    predictions = []
    for idx in batch_indices(indices):
        batch = SimpleNamespace(smi=[[str(smiles[i])] for i in idx])
        out = model(batch).reshape(-1)
        predictions.append((torch.sigmoid(out) if task == "classification" else out).cpu().numpy())
    return np.concatenate(predictions).astype(np.float32)


def train_pair(api, split, y, task, seed, device):
    smiles = split["drug"].astype(str).to_numpy()
    fit = np.flatnonzero(split["split"].isin(["train", "valid"]).to_numpy())
    oof = np.full(len(y), np.nan, dtype=np.float32)
    with graph_source(api, build_graphs(api, smiles)):
        for train, held in make_folds(y, fit, task, seed):
            model = fit_model(api, smiles, train, y[train], task, device, seed)
            oof[held] = predict(model, smiles, held, task)
            del model
        model = fit_model(api, smiles, fit, y[fit], task, device, seed)
        final = predict(model, smiles, np.arange(len(y)), task)
    if not np.isfinite(oof[fit]).all() or not np.isfinite(final).all():
        raise ValueError("Incomplete or nonfinite FH-GNN predictions")
    return final, oof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--dataset", choices=FH, required=True)
    parser.add_argument("--seed", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    split = load_split(args.dataset, args.seed)
    y = load_labels(args.dataset, split)
    task = metric_and_task(args.dataset)[1]
    final, oof = train_pair(upstream(args.upstream), split, y, task, args.seed, args.device)
    path = args.output_dir / args.dataset / f"seed_{args.seed:03d}"
    path.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path / "predictions.npz", y=y, split=split["split"].to_numpy(dtype=str),
                        source=split["source"].to_numpy(dtype=str), source_row_id=split["source_row_id"].to_numpy(),
                        final_pred=final, oof_pred=oof)


if __name__ == "__main__":
    main()
