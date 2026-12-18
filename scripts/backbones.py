#!/usr/bin/env python3
"""Fit and compare GNN backbones and FH-GNN residual corrections (Table 5, Tables S14 and S23)."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib
import io
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from _experiment_shards import run_shards
from gric import DEFAULT_RIDGE_ALPHA, PROBABILITY_CLIP_EPS, GRiC, closed_form_ridge
from recap.correction.residual import apply_additive
from recap.data.datasets import ADMET_DATASETS, parse_datasets, parse_seeds
from recap.data.loaders import (
    load_features,
    load_gnn_cache,
    load_labels,
    load_split,
    metric_and_task,
)
from recap.encoders.gnn import GnnConfig, _fit_model, _mol_to_graph, _predict
from recap.eval.metrics import aligned, score_all, score_metric
from recap.paths import RESULTS_ROOT
from recap.preprocess.manual import ManualPreprocessor, preprocess_manual

NINE_BACKBONES: tuple[str, ...] = (
    "gcn",
    "gin",
    "gat",
    "sage",
    "gcn_wide",
    "attentivefp",
    "dmpnn",
    "gine_deep",
    "attentivefp_deep",
)
DMPNN_TUNE_GRID: list[dict[str, int]] = [
    {"hidden_dim": h, "n_layers": d} for h in (128, 256) for d in (3, 5)
]
FHGNN_SUPPORTED_TASKS: tuple[str, ...] = (
    "ames",
    "cyp2c9_substrate_carbonmangels",
    "half_life_obach",
    "vdss_lombardo",
)
FHGNN_COMMIT_PIN = "5c2a47bf8c93bb8fd1c533d2c531e08a73b1a6df"


def _score_cached_backbones_one(
    dataset: str,
    seed: int,
    backbones: tuple[str, ...],
    with_oof: bool,
) -> list[dict[str, object]]:
    """Score bare GNN, pure-IS GRiC, same-split Feature-only, and optional OOF on train caches."""
    split = load_split(dataset, seed)
    labels = load_labels(dataset, split).astype(np.float64)
    metric, task = metric_and_task(dataset)
    clf = task == "classification"
    fit = split["split"].eq("train").to_numpy()
    test = split["split"].eq("test").to_numpy()
    raw_features = load_features("all", dataset, split)[0]
    x_std = preprocess_manual(raw_features, fit).astype(np.float64)

    feat_pred = closed_form_ridge(x_std[fit], labels[fit], x_std[test], alpha=DEFAULT_RIDGE_ALPHA)
    if clf:
        feat_pred = np.clip(feat_pred, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)

    rows: list[dict[str, object]] = []
    for backbone in backbones:
        _, oof, frozen = load_gnn_cache(
            backbone, dataset, seed, split, require_oof=with_oof, fit_on="train"
        )
        base = frozen[test].astype(np.float64)
        if clf:
            base = np.clip(base, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)

        predictions: dict[str, np.ndarray] = {
            "gnn_only": base,
            "feature_only_same_split": feat_pred,
            "gric_is": GRiC(task).fit(raw_features[fit], labels[fit], frozen[fit]).predict(raw_features[test], base),
        }
        if with_oof and oof is not None:
            predictions["gric_oof"] = (
                GRiC(task).fit(raw_features[fit], labels[fit], oof[fit]).predict(raw_features[test], base)
            )
        for variant, pred in predictions.items():
            rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "backbone": backbone,
                    "variant": variant,
                    "split": "test",
                    "metric": metric,
                    "task": task,
                    "value": float(score_metric(labels[test], pred, metric)),
                    **score_all(labels[test], pred, task),
                }
            )
    return rows


def _run_tuned_dmpnn_one(dataset: str, seed: int, device: str) -> list[dict[str, object]]:
    """Train validation-tuned early-stopped D-MPNN and score GRiC + same-split Feature-only."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    split = load_split(dataset, seed)
    labels = load_labels(dataset, split)
    metric, task = metric_and_task(dataset)
    clf = task == "classification"
    sp = split["split"].to_numpy()
    tr = sp == "train"
    te = sp == "test"
    tr_idx = np.flatnonzero(tr)
    va_idx = np.flatnonzero(sp == "valid")
    graphs = [_mol_to_graph(s, y) for s, y in zip(split["drug"], labels)]

    best = None
    for grid_cfg in DMPNN_TUNE_GRID:
        cfg = GnnConfig(
            dataset=dataset,
            seed=seed,
            architecture="dmpnn",
            hidden_dim=grid_cfg["hidden_dim"],
            n_layers=grid_cfg["n_layers"],
            epochs=200,
            lr=1e-3,
            batch_size=128,
            device=device,
            early_stop=True,
            patience=25,
        )
        model = _fit_model(graphs, tr_idx, cfg, task, val_indices=va_idx)
        vp = _predict(model, graphs, va_idx, cfg, task)
        if clf:
            vp = np.clip(vp, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
        vscore = aligned(score_metric(labels[va_idx], vp, metric), metric)
        if best is None or vscore > best[0]:
            best = (vscore, model, cfg, grid_cfg)
    assert best is not None
    _, model, cfg, sel_cfg = best

    fin = _predict(model, graphs, np.arange(len(graphs)), cfg, task)
    if clf:
        fin = np.clip(fin, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
    raw = load_features("all", dataset, split)[0]
    x_std = preprocess_manual(raw, tr).astype(np.float64)
    feat_pred = closed_form_ridge(x_std[tr], labels[tr].astype(np.float64), x_std[te], alpha=DEFAULT_RIDGE_ALPHA)
    if clf:
        feat_pred = np.clip(feat_pred, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
    gric_pred = GRiC(task).fit(raw[tr], labels[tr], fin[tr]).predict(raw[te], fin[te])

    rows: list[dict[str, object]] = []
    for name, pred in (
        ("gnn_only", fin[te]),
        ("feature_only_same_split", feat_pred),
        ("gric_is", gric_pred),
    ):
        rows.append(
            {
                "dataset": dataset,
                "seed": seed,
                "backbone": "dmpnn_strong",
                "variant": name,
                "sel_hidden": sel_cfg["hidden_dim"],
                "sel_depth": sel_cfg["n_layers"],
                "split": "test",
                "metric": metric,
                "task": task,
                "value": float(score_metric(labels[te], pred, metric)),
                **score_all(labels[te], pred, task),
            }
        )
    return rows


def _load_upstream_fhgnn(directory: Path) -> SimpleNamespace:
    directory = directory.resolve()
    commit = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
    if commit != FHGNN_COMMIT_PIN:
        raise ValueError(f"Expected FH-GNN commit {FHGNN_COMMIT_PIN}, found {commit}.")
    for git_args in (["diff", "--quiet"], ["diff", "--cached", "--quiet"]):
        subprocess.run(["git", "-C", str(directory), *git_args], check=True)
    sys.path.insert(0, str(directory))
    mods = [importlib.import_module(name) for name in ("featurization", "loader", "fhgnn")]
    return SimpleNamespace(features=mods[0], loader=mods[1], model=mods[2])


@contextmanager
def _fhgnn_graph_source(api: SimpleNamespace, graphs: dict[str, object]):
    with patch.object(api.features, "open", lambda *_a, **_k: io.BytesIO(), create=True), patch.object(
        api.features, "pickle", SimpleNamespace(load=lambda _h: graphs)
    ):
        yield


def train_official_fhgnn_cell(
    upstream_dir: Path,
    dataset: str,
    seed: int,
    device: str,
    output_dir: Path,
) -> None:
    """Train official 100-epoch FH-GNN (full + 3-fold OOF) for one supported TDC endpoint."""
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    api = _load_upstream_fhgnn(upstream_dir)
    split = load_split(dataset, seed)
    y = load_labels(dataset, split)
    _, task = metric_and_task(dataset)
    smiles = split["drug"].astype(str).to_numpy()
    fit = np.flatnonzero(split["split"].isin(["train", "valid"]).to_numpy())

    graphs = {}
    for row_idx, smi in enumerate(smiles):
        if smi in graphs:
            continue
        graph = api.loader.HiMolGraph(str(smi))
        fp = np.asarray(graph.fp_x)
        if fp.shape != (1, 6338) or not np.isfinite(fp).all() or not fp.any():
            raise ValueError(f"Upstream FH-GNN featurizer failed at row {row_idx} ({smi!r}).")
        graphs[smi] = graph

    splitter = (
        StratifiedKFold(3, shuffle=True, random_state=seed)
        if task == "classification"
        else KFold(3, shuffle=True, random_state=seed)
    )
    folds = [(fit[a], fit[b]) for a, b in splitter.split(np.zeros(len(fit)), y[fit])]

    def fit_and_predict(fit_rows: np.ndarray, eval_rows: np.ndarray) -> np.ndarray:
        torch.random.default_generator.manual_seed(seed)
        if torch.device(device).type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = api.model.FHGNN(
            data_name="gric_adapter",
            atom_fdim=89,
            bond_fdim=98,
            fp_fdim=6338,
            hidden_size=512,
            depth=7,
            device=torch.device(device),
            out_dim=1,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        rng = np.random.default_rng(seed)
        targets = (2.0 * y[fit_rows] - 1.0) if task == "classification" else y[fit_rows].astype(np.float64)
        lookup = {int(r): pos for pos, r in enumerate(fit_rows)}
        for _ in range(100):
            model.train()
            order = rng.permutation(fit_rows)
            chunks = [order[i : i + 64] for i in range(0, len(order), 64)]
            if len(chunks) > 1 and len(chunks[-1]) == 1:
                chunks[-2] = np.r_[chunks[-2], chunks.pop()]
            for idx_b in chunks:
                batch = SimpleNamespace(smi=[[str(smiles[i])] for i in idx_b])
                yb = torch.tensor(targets[[lookup[int(i)] for i in idx_b]], dtype=torch.float32, device=device)
                opt.zero_grad(set_to_none=True)
                logits = model(batch).reshape(-1)
                loss = (
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        logits.double(), (yb.double() + 1.0) / 2.0
                    )
                    if task == "classification"
                    else torch.mean((logits - yb.double()) ** 2)
                )
                loss.backward()
                opt.step()
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(eval_rows), 64):
                idx_b = eval_rows[i : i + 64]
                out = model(SimpleNamespace(smi=[[str(smiles[j])] for j in idx_b])).reshape(-1)
                preds.append((torch.sigmoid(out) if task == "classification" else out).cpu().numpy())
        return np.concatenate(preds).astype(np.float32)

    oof = np.full(len(y), np.nan, dtype=np.float32)
    with _fhgnn_graph_source(api, graphs):
        for tr_f, ho_f in folds:
            oof[ho_f] = fit_and_predict(tr_f, ho_f)
        final = fit_and_predict(fit, np.arange(len(y)))

    cell_dir = output_dir / dataset / f"seed_{seed:03d}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cell_dir / "predictions.npz",
        y=y,
        split=split["split"].to_numpy(dtype=str),
        source=split["source"].to_numpy(dtype=str),
        source_row_id=split["source_row_id"].to_numpy(),
        final_pred=final,
        oof_pred=oof,
    )


def score_official_fhgnn_bank(bank_dir: Path, output_csv: Path) -> None:
    """Score bare FH-GNN, in-sample GRiC, and 3-fold OOF GRiC."""
    rows: list[dict[str, object]] = []
    for ds in FHGNN_SUPPORTED_TASKS:
        metric, task = metric_and_task(ds)
        clf = task == "classification"
        for seed in range(1, 6):
            split = load_split(ds, seed)
            y = load_labels(ds, split).astype(np.float64)
            with np.load(bank_dir / ds / f"seed_{seed:03d}" / "predictions.npz", allow_pickle=False) as z:
                p = z["final_pred"].astype(np.float64)
                q = z["oof_pred"].astype(np.float64)
            fit = split["split"].isin(["train", "valid"]).to_numpy()
            test = split["split"].eq("test").to_numpy()
            raw = load_features("all", ds, split)[0]
            x = ManualPreprocessor().fit(raw[fit]).transform(raw).astype(np.float64)
            if clf:
                p = np.clip(p, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                q = np.clip(q, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)

            r_is = y[fit] - p[fit]
            r_oof = y[fit] - q[fit]
            c_is = closed_form_ridge(x[fit], r_is, x[test], alpha=DEFAULT_RIDGE_ALPHA)
            c_oof = closed_form_ridge(x[fit], r_oof, x[test], alpha=DEFAULT_RIDGE_ALPHA)
            pred_is = apply_additive(p[test], c_is.astype(np.float32), 1.0, task)
            pred_oof = apply_additive(p[test], c_oof.astype(np.float32), 1.0, task)

            rms_is = float(np.sqrt(np.mean(r_is**2)))
            rms_oof = float(np.sqrt(np.mean(r_oof**2)))
            rows.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "task": task,
                    "metric": metric,
                    "fhgnn_base": float(score_metric(y[test], p[test], metric)),
                    "gric_is": float(score_metric(y[test], pred_is, metric)),
                    "gric_oof": float(score_metric(y[test], pred_oof, metric)),
                    "rms_is": rms_is,
                    "rms_oof": rms_oof,
                    "rms_ratio": rms_is / max(rms_oof, 1e-12),
                }
            )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def summarize_backbones(cached: Path, tuned: Path, out: Path) -> None:
    """Compare scores on exactly the same assays and seeds for each Table 5 backbone."""
    methods = ["gnn_only", "gric_is", "feature_only_same_split"]
    parts = []
    for directory, networks in ((cached, NINE_BACKBONES), (tuned, ("dmpnn_strong",))):
        for dataset in ADMET_DATASETS:
            metric, _ = metric_and_task(dataset)
            for seed in range(1, 6):
                rows = pd.read_csv(directory / f"{dataset}_seed{seed:03d}.csv")
                scores = rows.query("dataset == @dataset and seed == @seed and metric == @metric and split == 'test'")
                scores = scores.pivot(index="backbone", columns="variant", values="value").loc[list(networks), methods]
                if not np.isfinite(scores.to_numpy()).all():
                    raise ValueError(f"Missing score for {dataset} seed {seed}")
                parts.append(scores.assign(dataset=dataset, metric=metric))
    means = pd.concat(parts).reset_index().groupby(["backbone", "dataset", "metric"])[methods].mean().reset_index()
    sign = np.where(means.metric == "mae", -1, 1)
    means["vs_base"] = (means.gric_is - means.gnn_only) * sign > 1e-12
    means["vs_feat"] = (means.gric_is - means.feature_only_same_split) * sign > 1e-12
    means["both"] = means.vs_base & means.vs_feat
    out.mkdir(parents=True, exist_ok=True)
    means.to_csv(out / "assays.csv", index=False)
    means.groupby("backbone")[["vs_base", "vs_feat", "both"]].sum().to_csv(out / "wins.csv")


def parse_args() -> argparse.Namespace:
    """Parse CLI subcommands."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bb = sub.add_parser("cached-backbones", help="Score 9 cached GNN backbones + Feature-only.")
    p_bb.add_argument("--datasets", default="all")
    p_bb.add_argument("--seeds", default="1:6")
    p_bb.add_argument("--backbones", nargs="+", choices=NINE_BACKBONES, default=NINE_BACKBONES)
    p_bb.add_argument("--with-oof", action="store_true")
    p_bb.add_argument("--out-name", default=None)

    p_dm = sub.add_parser("tuned-dmpnn", help="Train/score validation-tuned D-MPNN add-on.")
    p_dm.add_argument("--datasets", default="all")
    p_dm.add_argument("--seeds", default="1:6")
    p_dm.add_argument("--device", default="cuda:0")
    p_dm.add_argument("--out-name", default="tuned_dmpnn_addon")

    p_sum = sub.add_parser("summarize", help="Aggregate Table 5 over seeds 1–5 using matched ridge scores.")
    p_sum.add_argument("--cached", type=Path, default=RESULTS_ROOT / "backbones_9_is")
    p_sum.add_argument("--tuned", type=Path, default=RESULTS_ROOT / "tuned_dmpnn_addon")
    p_sum.add_argument("--out", type=Path, default=RESULTS_ROOT / "backbones_summary")

    p_tfh = sub.add_parser("train-fhgnn", help="Train official upstream FH-GNN on a supported TDC task.")
    p_tfh.add_argument("--upstream", type=Path, required=True)
    p_tfh.add_argument("--dataset", choices=FHGNN_SUPPORTED_TASKS, required=True)
    p_tfh.add_argument("--seed", type=int, choices=range(1, 6), required=True)
    p_tfh.add_argument("--device", default="cuda:0")
    p_tfh.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "fhgnn_bank")

    p_sfh = sub.add_parser("score-fhgnn", help="Score IS and OOF GRiC on official FH-GNN bank.")
    p_sfh.add_argument("--bank", type=Path, default=RESULTS_ROOT / "fhgnn_bank")
    p_sfh.add_argument("--output", type=Path, default=RESULTS_ROOT / "fhgnn_is_vs_oof.csv")

    return parser.parse_args()


def main() -> int:
    """Dispatch backbone and FH-GNN subcommands."""
    args = parse_args()
    if args.command == "cached-backbones":
        out_name = args.out_name or ("backbones_9_is_oof" if args.with_oof else "backbones_9_is")
        b_list = tuple(sorted(set(args.backbones)))
        settings = {"experiment": "cached_backbones_9", "with_oof": args.with_oof, "backbones": list(b_list)}
        run_shards(
            RESULTS_ROOT / out_name,
            parse_datasets(args.datasets),
            parse_seeds(args.seeds),
            settings,
            lambda d, s: _score_cached_backbones_one(d, s, b_list, args.with_oof),
        )
    elif args.command == "tuned-dmpnn":
        datasets = list(ADMET_DATASETS) if args.datasets == "all" else parse_datasets(args.datasets)
        out_dir = RESULTS_ROOT / args.out_name
        out_dir.mkdir(parents=True, exist_ok=True)
        for ds in datasets:
            for seed in parse_seeds(args.seeds):
                shard = out_dir / f"{ds}_seed{seed:03d}.csv"
                if shard.exists():
                    continue
                pd.DataFrame(_run_tuned_dmpnn_one(ds, seed, args.device)).to_csv(shard, index=False)
                print(f"[{args.device}] {shard.name} done", flush=True)
    elif args.command == "summarize":
        summarize_backbones(args.cached, args.tuned, args.out)
    elif args.command == "train-fhgnn":
        train_official_fhgnn_cell(args.upstream, args.dataset, args.seed, args.device, args.output_dir)
    elif args.command == "score-fhgnn":
        score_official_fhgnn_bank(args.bank, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
