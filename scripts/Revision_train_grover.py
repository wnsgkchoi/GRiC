"""Rebuild the six Biogen GROVER IS/OOF and timing controls from source.

Requires descriptastorus==2.8.0, the official tencent-ailab/grover checkout
at 40b6d97098e4508687912f3c05eca369fc2c6213, and its official GROVERbase
checkpoint. The public Biogen MPNN train/test CSVs are fetched or read from
--raw-dir. Each seed uses one full fit for scoring plus a separate timing
replicate and three OOF fits. Completed cells can be reused across calls.
"""
import argparse
from copy import copy
import hashlib
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
from torch.utils.data import DataLoader

from recap.paths import DATA_ROOT, RESULTS_ROOT
from Revision_backbone_checks import ASSAYS, MODELS
from Revision_external_common import canonical, feature_matrix, source_file


COMMIT = "40b6d97098e4508687912f3c05eca369fc2c6213"
WEIGHT_SHA = "47e095880d71baf29ea6f6253473cd56d5406213fa82959c6e14ea469e06b1de"
BIOGEN = "https://raw.githubusercontent.com/molecularinformatics/Computational-ADME/b00df003de117ce9e5b381afd886095c5f2af2d5/MPNN/"
FILES = {'ADME_HLM_test.csv': 'b26b2a2199602b954d66b5daba4ca69c35916d5028b23091b229fc93efcd1dc1',
 'ADME_HLM_train.csv': '00bad049ea72cda9fef62dd9f68411673b4de3cbf977efb948befd1ae3338819',
 'ADME_MDR1_ER_test.csv': 'c17a168d9e9d8ed0de67a1ab0191a795ae75181163b5d902db3a7f33ab42f303',
 'ADME_MDR1_ER_train.csv': '5facb20d38628111469644db338a5351fa9e766adba4715292760f5a05ea07cc',
 'ADME_RLM_test.csv': '7467799c8727be5599b0a76b08f60fbeec92bf9533cc8213a511b9f0b977b1c1',
 'ADME_RLM_train.csv': '38144705d2809b08ba548bf6660a37b9ee30bd09eeef208e67af13a9fac27c26',
 'ADME_Sol_test.csv': '8f9efd2deef045ddcfbcd871d458d3b619fa80463094fd0ae9dec3a2fa69718f',
 'ADME_Sol_train.csv': '61386580c8d74867c9d7bdcccc0fc59943f872e1afb8f541ba3a92d1af270e08',
 'ADME_hPPB_test.csv': '191a89a583571977b34297a61b724797cbdd288a3e80175edc8c62814a7ed089',
 'ADME_hPPB_train.csv': '3f35823e1e8d156acef5d2a3e1ea506af4fc3b351ab804f6f5cadd5cba5ab77a',
 'ADME_rPPB_test.csv': '9b3f624fe33c3979855cce4144b8c95d50b70de09b06d60448962170bfd952b4',
 'ADME_rPPB_train.csv': '546b6ccc0ef67702df367328e90f64266564c627d8ad59e7fe228c8344f77537'}


def setup(upstream, checkpoint):
    path = upstream.resolve()
    commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if commit != COMMIT:
        raise ValueError(f"Expected official GROVER commit {COMMIT}, got {commit}")
    for args in (["diff", "--quiet"], ["diff", "--cached", "--quiet"]):
        subprocess.run(["git", "-C", str(path), *args], check=True)
    with checkpoint.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHT_SHA:
            raise ValueError("Expected the original GROVERbase checkpoint")
    sys.path.insert(0, str(path))


def study_data(raw_dir, assay):
    tables = []
    for split in ("train", "test"):
        name = f"ADME_{assay}_{split}.csv"
        tables.append(pd.read_csv(source_file(raw_dir, name, BIOGEN + name, FILES[name])))
    frame = pd.concat(tables, ignore_index=True)
    smiles = frame.smiles.to_numpy(dtype=str)
    ids = np.array([canonical(s) for s in smiles], dtype=str)
    return smiles, ids, frame.activity.to_numpy(dtype=float), len(tables[0])


def membership(ids, n_train, seed):
    rows = list(range(n_train))
    random.Random(seed).shuffle(rows)
    train, valid, unused = np.split(np.asarray(rows), [int(.8*n_train), int(.9*n_train)])
    readout = unused[~np.isin(ids[unused], ids[np.r_[train, valid]])]
    fit = np.union1d(train, readout)
    valid = valid[~np.isin(ids[valid], ids[fit])]
    split = GroupKFold(3, shuffle=True, random_state=20261115+seed)
    folds = [(fit[a], fit[b]) for a, b in split.split(fit, groups=ids[fit])]
    return fit, valid, folds


def settings(pretrained, fusion, cuda):
    from grover.util.parsing import add_finetune_args
    parser = argparse.ArgumentParser()
    add_finetune_args(parser)
    args = parser.parse_args([])
    vars(args).update(vars(pretrained["args"]))
    vars(args).update(cuda=cuda, dataset_type="regression", features_only=False, features_generator=None,
                      features_dim=200 if fusion else 0, features_size=200 if fusion else 0, self_attention=False,
                      num_tasks=1, output_size=1, parser_name="finetune", ffn_hidden_size=200, ffn_num_layers=2,
                      dropout=.1, embedding_output_type="atom", bond_drop_rate=0, batch_size=8, no_cache=False,
                      epochs=60, warmup_epochs=2., max_lr=1e-4, init_lr=1e-5, final_lr=1e-5, fine_tune_coff=1.,
                      weight_decay=1e-7, distinct_init=False, dist_coff=.1)
    return args


def molecules(smiles, y, indices, args, features=None):
    from grover.data import MoleculeDatapoint, MoleculeDataset
    return MoleculeDataset([MoleculeDatapoint(line=[str(smiles[i]), str(float(t))], args=args,
                             features=None if features is None else features[i]) for i, t in zip(indices, y)])


def features_200(smiles, args):
    args = copy(args)
    args.features_generator = ["rdkit_2d_normalized"]
    data = molecules(smiles, np.zeros(len(smiles)), np.arange(len(smiles)), args)
    features = np.array([point.features for point in data], dtype=np.float32)
    if features.shape != (len(smiles), 200) or not np.isfinite(features).all():
        raise ValueError("Unexpected GROVER normalized features")
    return features


def loader(data, args, cache, batch_size, shuffle=False):
    from grover.data import MolCollator
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      collate_fn=MolCollator(shared_dict=cache, args=args))


@torch.no_grad()
def infer(model, data, args, cache, mean, sd):
    model.eval()
    # The archived validation and export both used singleton batches.
    predictions = []
    for _, batch, features, _, _ in loader(data, args, cache, 1):
        values = model(batch, features).detach().cpu().numpy().reshape(-1) * sd + mean
        predictions.extend(values.tolist())
    return np.asarray(predictions)


def neural_fit(smiles, y, fit, valid, predict_at, args, features, checkpoint, optimizer_seed, device):
    from grover.util.utils import build_model, build_optimizer, build_lr_scheduler
    from task.train import train

    start = time.perf_counter()
    random.seed(optimizer_seed)
    np.random.seed(optimizer_seed)
    torch.manual_seed(optimizer_seed)
    args = copy(args)
    args.train_data_size = len(fit)
    mean, sd = y[fit].mean(), y[fit].std()
    if sd <= 0:
        raise ValueError("Training targets have zero variance")
    trainset = molecules(smiles, (y[fit]-mean)/sd, fit, args, features)
    validset = molecules(smiles, np.zeros(len(valid)), valid, args, features)
    model = build_model(args)
    state = model.state_dict()
    pretrained = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    matches = {k: v for k, v in pretrained.items() if k in state and state[k].shape == v.shape}
    encoder = [k for k in state if k.startswith("grover.")]
    if len(encoder) != 106 or not set(encoder) <= matches.keys():
        raise ValueError("Wrong pretrained encoder")
    state.update(matches)
    model.load_state_dict(state)
    del state, pretrained, matches
    model.to(device)
    cache = {}
    train_loader = loader(trainset, args, cache, args.batch_size, shuffle=True)
    optimizer = build_optimizer(model, args)
    scheduler = build_lr_scheduler(optimizer, args)
    loss_fn = model.get_loss_func(args)
    best, best_epoch, steps = np.inf, -1, 0
    with tempfile.TemporaryFile() as best_state:
        for epoch in range(args.epochs):
            steps, _ = train(epoch, model, train_loader, loss_fn, optimizer, scheduler, cache, args, n_iter=steps)
            pred = infer(model, validset, args, cache, mean, sd)
            mse = np.mean((y[valid] - pred)**2)
            if not np.isfinite(mse):
                raise ValueError("Nonfinite checkpoint validation MSE")
            if mse < best:
                best, best_epoch = mse, epoch
                best_state.seek(0)
                torch.save(model.state_dict(), best_state)
            if epoch+1 >= 30 and epoch-best_epoch >= 20:
                break
        seconds = time.perf_counter()-start
        best_state.seek(0)
        model.load_state_dict(torch.load(best_state, map_location=device, weights_only=True))
    replay = infer(model, validset, args, cache, mean, sd)
    if not np.isclose(np.mean((y[valid] - replay)**2), best, rtol=2e-5, atol=2e-5):
        raise ValueError("Selected GROVER checkpoint failed validation replay")
    out = molecules(smiles, np.zeros(len(predict_at)), predict_at, args, features)
    scores = infer(model, out, args, cache, mean, sd)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite frozen predictions")
    return scores, seconds


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        np.savez_compressed(tmp, **arrays)
    Path(tmp.name).replace(path)


def run(args, assay, model):
    smiles, ids, y, n_train = study_data(args.raw_dir, assay)
    test = np.arange(n_train, len(y))
    root = args.output_dir
    assay_path = root/"assays"/f"{assay}.npz"
    if not assay_path.exists():
        save_npz(assay_path, x=feature_matrix(smiles), y=y, canonical=ids)
    pretrained = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = settings(pretrained, model == "grover_fusion", args.device == "cuda")
    del pretrained
    x200 = features_200(smiles, config) if model == "grover_fusion" else None
    for seed in args.seeds:
        key = Path(model) / assay / f"seed_{seed:03d}"
        jobs = root/"jobs"/key/"times.csv"
        if jobs.exists():
            continue
        fit, valid, folds = membership(ids, n_train, seed)
        q = np.full(len(y), np.nan)
        coverage = np.zeros(len(y), dtype=int)
        elapsed = []
        fit_args = (config, x200, args.checkpoint)
        p, _ = neural_fit(smiles, y, fit, valid, np.arange(len(y)), *fit_args, seed, args.device)
        _, seconds = neural_fit(smiles, y, fit, valid, valid, *fit_args, seed+100, args.device)
        elapsed.append(("repeat_FR", None, seconds))
        for fold, (train, held) in enumerate(folds):
            q[held], seconds = neural_fit(smiles, y, train, valid, held, *fit_args, seed, args.device)
            coverage[held] += 1
            elapsed.append(("oof", fold, seconds))
        if not np.array_equal(np.flatnonzero(coverage == 1), fit):
            raise ValueError("Missing OOF predictions")
        save_npz(root/"bank"/key/"predictions.npz", pred__A0__native=p)
        save_npz(root/"bank"/key/"oof_assembly.npz", fr=fit, q=q, coverage=coverage)
        save_npz(root/"test"/key/"predictions.npz", test_indices=test, canonical=ids[test], y=y[test])
        jobs.parent.mkdir(parents=True, exist_ok=True)
        rows = [dict(base=model, assay=assay, seed=seed, kind=kind, fold=fold, training_validation_seconds=s,
                     status="complete", exit_code=0, audited=True) for kind, fold, s in elapsed]
        with tempfile.NamedTemporaryFile(mode="w", dir=jobs.parent, delete=False) as tmp:
            pd.DataFrame(rows).to_csv(tmp, index=False)
        Path(tmp.name).replace(jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--raw-dir", type=Path, default=DATA_ROOT/"biogen_mpnn")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_ROOT/"revision_grover")
    parser.add_argument("--assay", choices=(*ASSAYS, "all"), default="all")
    parser.add_argument("--model", choices=(*MODELS, "all"), default="all")
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="For CUDA, select the GPU with CUDA_VISIBLE_DEVICES.")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=True)
    setup(args.upstream, args.checkpoint)
    for assay in ASSAYS if args.assay == "all" else [args.assay]:
        for model in MODELS if args.model == "all" else [args.model]:
            run(args, assay, model)


if __name__ == "__main__":
    main()
