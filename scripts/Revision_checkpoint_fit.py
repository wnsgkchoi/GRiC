"""Generate the checkpoint/width study from the public TDC splits and feature blocks.

fit writes held-out forecasts only. It compares the epoch-20 checkpoint to
the epoch chosen among 20, 50 and 100 on an inner canonical-identity split;
the two readouts always use checkpoints from the same complete-pool refit.
Width 128 uses three OOF folds and the final GNN at all 22 endpoints. The
64/256 width variants only train the final GNN, at the six named endpoints.
Repeat with the same --bank for additional endpoints, seeds or widths.
score converts the bank into training_scores.csv and training_contrasts.csv
for Revision_checkpoint_width.py. A full paper reconstruction needs both
backbones, budgets, all five seeds and all prescribed widths. The original
GCN training used CUDA; floating-point results can depend on hardware.
"""
import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from torch_geometric.loader import DataLoader

from Revision_fitting_size import DATASETS as WIDTH_ENDPOINTS, make_schedule
from Revision_matched import PENALTY
from recap.correction.residual import CLIP_EPS
from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
from recap.encoders import gnn
from recap.eval.metrics import score_metric
from recap.preprocess.manual import preprocess_encoder, preprocess_manual

EPOCHS = (20, 50, 100)
MODES = ("fixed20", "selected")


def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else "INVALID:" + smiles


def trajectory(graphs, rows, config, task, epochs, validation=None):
    """Evaluate the inner set every epoch, as in the original training RNG sequence."""
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    net = gnn.MolecularGraphEncoder(graphs[0].x.shape[1], config.hidden_dim, task,
                                    config.architecture, config.n_layers, config.n_timesteps).to(config.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.lr)
    loss_fn = torch.nn.MSELoss() if task == "regression" else torch.nn.BCEWithLogitsLoss()
    batches = DataLoader([graphs[i] for i in rows], config.batch_size, shuffle=True)
    valid = None if validation is None else DataLoader([graphs[i] for i in validation], config.batch_size)
    states, scores = {}, {}
    for epoch in range(1, max(epochs) + 1):
        net.train()
        for batch in batches:
            batch = batch.to(config.device)
            optimizer.zero_grad(set_to_none=True)
            output, _ = net(batch)
            loss = loss_fn(output, batch.y.float())
            loss.backward()
            optimizer.step()
        if valid is not None:
            net.eval()
            value = torch.zeros((), device=config.device)
            with torch.no_grad():
                for batch in valid:
                    batch = batch.to(config.device)
                    output, _ = net(batch)
                    value += loss_fn(output, batch.y.float()) * len(batch.y)
            if epoch in epochs:
                scores[epoch] = value.item() / len(validation)
                if not np.isfinite(scores[epoch]):
                    raise ValueError("Nonfinite validation loss")
        elif epoch in epochs:
            states[epoch] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return net, states, scores


def inner_parts(frame, y, fit, groups, task, seed, width):
    cfg = gnn.GnnConfig(seed=seed)
    outer = [(fit[a], fit[b]) for a, b in gnn._oof_splits(cfg, frame, y, fit, task)] if width == 128 else []
    roles = [(i+1, a, b) for i, (a, b) in enumerate(outer)] + [(4, fit, None)]
    result = []
    for number, rows, held in roles:
        split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed + 10000*number)
        a, b = next(split.split(rows, groups=groups[rows]))
        if task == "classification" and any(len(np.unique(y[z])) < 2 for z in (rows[a], rows[b])):
            return []
        result.append((seed + 100000*number, rows, held, rows[a], rows[b]))
    return result


def run_cell(dataset, seed, arch, width, frame, y, total, device, out):
    metric, task = metric_and_task(dataset)
    groups = frame.drug.map(canonical).to_numpy(dtype=str)
    test = frame.split.eq("test").to_numpy()
    fit = np.flatnonzero(~test)
    parts = inner_parts(frame, y, fit, groups, task, seed, width)
    if not parts:
        print(f"One-class inner split: {dataset}/{seed}/{arch}/{width}/N={len(fit)}", flush=True)
        return
    graphs = [gnn._mol_to_graph(s, 0. if held else value) for s, value, held in zip(frame.drug, y, test)]
    raw = load_features("all", dataset, frame)[0]
    x = preprocess_manual(raw, ~test)
    data = {mode: {} for mode in MODES}
    if width == 128:
        for mode in MODES:
            data[mode]["oof"] = np.full(len(y), np.nan, dtype=np.float32)
    chosen = []
    for model_seed, rows, held, inner, valid in parts:
        config = gnn.GnnConfig(architecture=arch, hidden_dim=width, seed=model_seed,
                               device=device, fit_on="trainval", dataset=dataset)
        _, _, scores = trajectory(graphs, inner, config, task, EPOCHS, valid)
        selected = min(EPOCHS, key=lambda e: (scores[e], e))
        chosen.append(selected)
        model, states, _ = trajectory(graphs, rows, config, task, {20, selected})
        for mode, epoch in zip(MODES, (20, selected)):
            model.load_state_dict(states[epoch])
            if held is None:
                all_rows = np.arange(len(y))
                data[mode]["base"] = gnn._predict(model, graphs, all_rows, config, task)
                data[mode]["embedding"] = gnn._embed(model, graphs, all_rows, config)
            else:
                data[mode]["oof"][held] = gnn._predict(model, graphs, held, config, task)

    def bound(a):
        return np.clip(a, CLIP_EPS, 1 - CLIP_EPS) if task == "classification" else a

    forecasts = {}
    for mode, bank in data.items():
        p = bound(bank["base"])
        forecasts[mode + "__base"] = p[test]
        h = preprocess_encoder(bank["embedding"], ~test)
        choices = {"concat": (np.column_stack((h, x)), None), "residual_is": (x, p)}
        if "oof" in bank:
            np.testing.assert_array_equal(np.isfinite(bank["oof"]), ~test)
            choices["residual_oof"] = (x, bound(bank["oof"]))
        for name, (features, anchor) in choices.items():
            response = y[fit].astype(float)
            if anchor is not None:
                response -= anchor[fit]
            for policy, alpha in (("sum3000", PENALTY), ("scaled3000", PENALTY*len(fit)/total)):
                pred = Ridge(alpha=alpha).fit(features[fit], response).predict(features).astype(np.float32)
                forecasts[f"{mode}__{name}__{policy}"] = bound(pred if anchor is None else p + pred)[test]
    temp = out.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(temp, **forecasts, dataset=dataset, seed=seed, backbone=arch, width=width,
                        budget="full" if len(fit) == total else "N100", task=task, metric=metric,
                        ids=frame.source_row_id.to_numpy()[test], canonical=groups[test], y=y[test],
                        unseen=~np.isin(groups[test], groups[fit]), selected_epochs=chosen)
    temp.replace(out)


def fit(args):
    for dataset in parse_datasets(args.datasets):
        _, task = metric_and_task(dataset)
        for seed in parse_seeds(args.seeds):
            frame = load_split(dataset, seed)
            y = load_labels(dataset, frame)
            total = frame.split.ne("test").sum()
            for entry in make_schedule(frame, y, task, seed, args.budgets):
                idx, n = entry["indices"], entry["n"]
                for arch in args.backbones:
                    for width in args.widths:
                        if width != 128 and dataset not in WIDTH_ENDPOINTS:
                            continue
                        path = args.bank / dataset / f"{arch}_{width}_{n}_seed{seed}.npz"
                        if path.is_file():
                            continue
                        path.parent.mkdir(parents=True, exist_ok=True)
                        run_cell(dataset, seed, arch, width, frame.iloc[idx].reset_index(drop=True),
                                 y[idx], total, args.device, path)


def bootstrap(pieces):
    groups = np.unique(np.concatenate([g for g, _ in pieces]))
    counts = np.zeros((len(groups), len(pieces)))
    totals = np.zeros_like(counts)
    for i, (g, diff) in enumerate(pieces):
        codes = np.searchsorted(groups, g)
        counts[:, i] = np.bincount(codes, minlength=len(groups))
        totals[:, i] = np.bincount(codes, weights=diff, minlength=len(groups))
    effect = np.mean(totals.sum(axis=0)/counts.sum(axis=0))
    rng = np.random.default_rng(101832)
    values = []
    if len(groups) >= 3:
        weights = np.full(len(groups), 1. / len(groups))
        for start in range(0, 1500, 64):
            draw = rng.multinomial(len(groups), weights, size=min(64, 1500-start))
            denominator = draw @ counts
            keep = (denominator > 0).all(axis=1)
            values.extend(np.mean((draw[keep] @ totals) / denominator[keep], axis=1))
    low, high = np.quantile(values, [.025, .975]) if values else (np.nan, np.nan)
    return dict(effect=effect, low=low, high=high, clusters=len(groups), repeats=len(pieces), valid_draws=len(values))


def score(bank, output):
    rows = []
    bases = {}
    contrasts = defaultdict(list)
    for file in sorted(bank.glob("*/*.npz")):
        if file.name.endswith(".tmp.npz"):
            continue
        with np.load(file, allow_pickle=False) as z:
            ds, arch, task, metric, budget, seed, width = (z[k].item() for k in
                    ("dataset", "backbone", "task", "metric", "budget", "seed", "width"))
            y, ids, groups, unseen = (z[k] for k in ("y", "ids", "canonical", "unseen"))
            if len(np.unique(ids)) != len(ids) or not np.isfinite(y).all():
                raise ValueError(f"Invalid held-out rows in {file}")
            data = {}
            for key in z.files:
                if "__" not in key:
                    continue
                mode, name = key.split("__", 1)
                pred = z[key]
                if pred.shape != y.shape or not np.isfinite(pred).all():
                    raise ValueError(f"Invalid prediction in {file}:{key}")
                error = pred.astype(float) - y
                loss = error**2 if task == "classification" else np.abs(error)
                if name == "base":
                    data[mode] = loss
                studies = (["duration"] if width == 128 else []) + (["width"] if ds in WIDTH_ENDPOINTS else [])
                for study in studies:
                    if study == "width" and "oof" in name:
                        continue
                    for scope, keep in (("all", np.ones(len(y), bool)), ("unseen", unseen)):
                        if not keep.any():
                            continue
                        official = (np.nan if task == "classification" and len(np.unique(y[keep])) < 2
                                    else score_metric(y[keep], pred[keep], metric))
                        rows.append(dict(experiment=study, assay=ds, backbone=arch, task=task, metric=metric,
                                         budget=budget, seed=seed, width=width, arm=name, mode=mode,
                                         scope=scope, rows=keep.sum(), loss=loss[keep].mean(), score=official))
            item = (ds, arch, task, seed, budget, width)
            if item in bases:
                raise ValueError(f"Duplicate fitted model {item}")
            bases[item] = (ids, groups, data)
            if width == 128:
                contrasts["duration", ds, arch, task, budget, "selected_minus_fixed20"].append(
                    (groups, data["selected"] - data["fixed20"]))
    if not rows:
        raise ValueError(f"No fitted checkpoint cells under {bank}")
    changes = {}
    for (ds, arch, task, seed, budget, width), (ids, groups, data) in bases.items():
        if width == 128:
            continue
        ref = bases.get((ds, arch, task, seed, budget, 128))
        if ref is None:
            raise ValueError(f"Width {width} requires a width-128 reference for {ds}/{arch}/{seed}/{budget}")
        np.testing.assert_array_equal(ref[0], ids)
        np.testing.assert_array_equal(ref[1], groups)
        for mode in MODES:
            diff = data[mode] - ref[2][mode]
            contrast = f"w{width}_minus_w128_{mode}"
            contrasts["width", ds, arch, task, budget, contrast].append((groups, diff))
            changes.setdefault((ds, arch, task, seed, contrast), {})[budget] = (ids, groups, diff)
    for (ds, arch, task, seed, contrast), values in changes.items():
        if {"N100", "full"} <= values.keys():
            small, full = values["N100"], values["full"]
            _, a, b = np.intersect1d(small[0], full[0], return_indices=True)
            np.testing.assert_array_equal(small[1][a], full[1][b])
            contrasts["width", ds, arch, task, "N100_minus_full", contrast].append(
                (small[1][a], small[2][a] - full[2][b]))
    summaries = []
    for (study, ds, arch, task, budget, contrast), pieces in contrasts.items():
        summaries.append(dict(experiment=study, assay=ds, backbone=arch, task=task, budget=budget,
                              arm="base", contrast=contrast, **bootstrap(pieces)))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "training_scores.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "training_contrasts.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    training = sub.add_parser("fit")
    training.add_argument("--bank", type=Path, required=True)
    training.add_argument("--datasets", default="all")
    training.add_argument("--backbones", nargs="+", choices=("gcn", "dmpnn"), default=("gcn", "dmpnn"))
    training.add_argument("--widths", type=int, nargs="+", choices=(64, 128, 256), default=(64, 128, 256))
    training.add_argument("--budgets", nargs="+", choices=("100", "full"), default=("100", "full"))
    training.add_argument("--seeds", default="1:6")
    training.add_argument("--device", default="cpu", help="cpu or a specific CUDA device")
    scoring = sub.add_parser("score")
    scoring.add_argument("--bank", type=Path, required=True)
    scoring.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "fit":
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        fit(args)
    else:
        score(args.bank, args.out)


if __name__ == "__main__":
    main()
