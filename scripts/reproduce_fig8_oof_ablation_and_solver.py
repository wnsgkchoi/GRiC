#!/usr/bin/env python3
"""Reproduce in-sample vs out-of-fold ablations, epoch contraction, GROVER, and solver checks.

Manuscript coverage:
    - Main Figure 8a,b & Supplementary Table S20: Multi-epoch self-damping sweep across
      {10, 20, 30, 40, 50, 100} epochs for train-only 2-layer GCN and 4-layer D-MPNN
      (1,320 models), measuring RMS_IS / RMS_OOF, ||c_IS|| / ||c_OOF||, test loss, and
      same-split Feature-only ridge.
    - Supplementary Table S19: Direct in-sample versus 3-fold OOF residual targets and
      within-endpoint seed SD ratios on the primary 20-epoch GCN.
    - Supplementary Table S23: Cross-fitting fold-count sensitivity K in {3, 5, 10}.
    - Results Section 3.5 OOF confounder checks: Canonical-molecule-grouped internal OOF
      folds (BBB, CL-Hepato, PPBR) and six-assay Biogen GROVER OOF & timing controls.
    - Supplementary Table S24: Numerical solver verification comparing closed-form
      Cholesky ridge against full-batch float64 PyTorch L-BFGS.

Subcommands:
    primary-is-vs-oof  Compare IS vs 3-fold OOF on primary 20-epoch GCN (Table S19).
    epoch-damping      Build or score {10..100}-epoch GCN & D-MPNN contraction (Fig 8a,b, Table S20).
    k-sensitivity      Run K in {3, 5, 10} OOF fold-count sensitivity (Table S23).
    grouped-oof        Run canonical-molecule-grouped internal OOF check on duplicate-bearing tasks.
    grover-train       Train six Biogen GROVER IS/OOF and wall-clock timing controls.
    grover-score       Score trained Biogen GROVER banks and report IS/OOF MAE & timing ratios.
    solver             Verify Cholesky vs float64 L-BFGS numerical equivalence (Table S21).
    gradient-linear    Compare closed-form ridge against mini-batch gradient-trained linear readouts (Table S21).

Example:
    python scripts/reproduce_fig8_oof_ablation_and_solver.py epoch-damping score
    python scripts/reproduce_fig8_oof_ablation_and_solver.py solver --residual-source oof
"""

from __future__ import annotations

import argparse
from copy import copy
import hashlib
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from _external_datasets import build_feature_matrix, canonical_smiles, fetch_verified_file
from gric import DEFAULT_RIDGE_ALPHA, PROBABILITY_CLIP_EPS, closed_form_ridge
from recap.correction.residual import apply_additive, residual_target, ridge_corrector
from recap.data.datasets import ADMET_DATASETS, parse_datasets, parse_seeds
from recap.data.loaders import (
    load_features,
    load_gnn_cache,
    load_labels,
    load_split,
    metric_and_task,
)
from recap.encoders.gnn import GnnConfig, _fit_model, _mol_to_graph, _predict, _splitter, prepare_gnn_cache
from recap.eval.metrics import score_metric
from recap.paths import DATA_ROOT, GNN_CACHE_ROOT, RESULTS_ROOT
from recap.preprocess.manual import ManualPreprocessor, preprocess_manual

EPOCH_SWEEP_GRID: tuple[tuple[str, str, str, int, int, int], ...] = (
    ("gcn", "gcn_ep10", "gcn", 2, 128, 10),
    ("gcn", "gcn", "gcn", 2, 128, 20),
    ("gcn", "gcn_ep30", "gcn", 2, 128, 30),
    ("gcn", "gcn_ep40", "gcn", 2, 128, 40),
    ("gcn", "gcn_ep50", "gcn", 2, 128, 50),
    ("gcn", "gcn_ep100", "gcn", 2, 128, 100),
    ("dmpnn", "dmpnn_ep10", "dmpnn", 4, 128, 10),
    ("dmpnn", "dmpnn_ep20", "dmpnn", 4, 128, 20),
    ("dmpnn", "dmpnn_ep30", "dmpnn", 4, 128, 30),
    ("dmpnn", "dmpnn_ep40", "dmpnn", 4, 128, 40),
    ("dmpnn", "dmpnn", "dmpnn", 4, 128, 50),
    ("dmpnn", "dmpnn_ep100", "dmpnn", 4, 128, 100),
)
KSENS_DATASETS: tuple[str, ...] = (
    "dili",
    "hia_hou",
    "bioavailability_ma",
    "cyp2c9_substrate_carbonmangels",
    "bbb_martins",
    "pgp_broccatelli",
    "cyp3a4_veith",
    "solubility_aqsoldb",
)
GROUPED_OOF_DATASETS: tuple[str, ...] = ("bbb_martins", "clearance_hepatocyte_az", "ppbr_az")
GROVER_ASSAYS: tuple[str, ...] = ("HLM", "MDR1_ER", "Sol", "hPPB", "rPPB", "RLM")
GROVER_MODELS: tuple[str, ...] = ("grover_graph", "grover_fusion")
GROVER_COMMIT_PIN = "40b6d97098e4508687912f3c05eca369fc2c6213"
GROVER_WEIGHT_SHA = "47e095880d71baf29ea6f6253473cd56d5406213fa82959c6e14ea469e06b1de"
BIOGEN_MPNN_URL = (
    "https://raw.githubusercontent.com/molecularinformatics/Computational-ADME/"
    "b00df003de117ce9e5b381afd886095c5f2af2d5/MPNN/"
)
BIOGEN_MPNN_SHA256: dict[str, str] = {
    "ADME_HLM_test.csv": "b26b2a2199602b954d66b5daba4ca69c35916d5028b23091b229fc93efcd1dc1",
    "ADME_HLM_train.csv": "00bad049ea72cda9fef62dd9f68411673b4de3cbf977efb948befd1ae3338819",
    "ADME_MDR1_ER_test.csv": "c17a168d9e9d8ed0de67a1ab0191a795ae75181163b5d902db3a7f33ab42f303",
    "ADME_MDR1_ER_train.csv": "5facb20d38628111469644db338a5351fa9e766adba4715292760f5a05ea07cc",
    "ADME_RLM_test.csv": "7467799c8727be5599b0a76b08f60fbeec92bf9533cc8213a511b9f0b977b1c1",
    "ADME_RLM_train.csv": "38144705d2809b08ba548bf6660a37b9ee30bd09eeef208e67af13a9fac27c26",
    "ADME_Sol_test.csv": "8f9efd2deef045ddcfbcd871d458d3b619fa80463094fd0ae9dec3a2fa69718f",
    "ADME_Sol_train.csv": "61386580c8d74867c9d7bdcccc0fc59943f872e1afb8f541ba3a92d1af270e08",
    "ADME_hPPB_test.csv": "191a89a583571977b34297a61b724797cbdd288a3e80175edc8c62814a7ed089",
    "ADME_hPPB_train.csv": "3f35823e1e8d156acef5d2a3e1ea506af4fc3b351ab804f6f5cadd5cba5ab77a",
    "ADME_rPPB_test.csv": "9b3f624fe33c3979855cce4144b8c95d50b70de09b06d60448962170bfd952b4",
    "ADME_rPPB_train.csv": "546b6ccc0ef67702df367328e90f64266564c627d8ad59e7fe228c8344f77537",
}


def run_primary_is_vs_oof(
    cache_version: str,
    datasets: list[str],
    seeds: list[int],
    output_csv: Path,
) -> None:
    """Compare pure in-sample GRiC against 3-fold OOF GRiC on the 20-epoch GCN (Table S19)."""
    rows: list[dict[str, object]] = []
    for ds in datasets:
        metric, task = metric_and_task(ds)
        clf = task == "classification"
        for seed in seeds:
            split = load_split(ds, seed)
            y = load_labels(ds, split).astype(np.float64)
            tv = split["split"].isin(["train", "valid"]).to_numpy()
            te = ~tv
            _, oof, p = load_gnn_cache(cache_version, ds, seed, split, require_oof=True, fit_on="trainval")
            p_f = p.astype(np.float64)
            q_f = oof.astype(np.float64)
            if clf:
                p_f = np.clip(p_f, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                q_f = np.clip(q_f, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            x = preprocess_manual(load_features("all", ds, split)[0], tv).astype(np.float64)
            corr_both = closed_form_ridge(
                x[tv], np.column_stack([y[tv] - p_f[tv], y[tv] - q_f[tv]]), x[te], alpha=DEFAULT_RIDGE_ALPHA
            )
            pred_is = apply_additive(p_f[te], corr_both[:, 0].astype(np.float32), 1.0, task)
            pred_oof = apply_additive(p_f[te], corr_both[:, 1].astype(np.float32), 1.0, task)
            rows.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "task": task,
                    "metric": metric,
                    "gnn_only": float(score_metric(y[te], p_f[te], metric)),
                    "gric_is": float(score_metric(y[te], pred_is, metric)),
                    "gric_oof": float(score_metric(y[te], pred_oof, metric)),
                }
            )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def build_epoch_damping_caches(
    datasets: list[str],
    seeds: list[int],
    device: str,
    only_versions: str | None,
    shard: str,
) -> None:
    """Build train-only GCN and D-MPNN caches across {10, 20, 30, 40, 50, 100} epochs."""
    sh_i, sh_n = (int(v) for v in shard.split("/"))
    allowed = set(only_versions.split(",")) if only_versions else None
    tasks = [
        (cv, arch, nl, hid, ep, ds, sd)
        for (_, cv, arch, nl, hid, ep) in EPOCH_SWEEP_GRID
        if allowed is None or cv in allowed
        for ds in datasets
        for sd in seeds
    ]
    mine = [t for k, t in enumerate(tasks) if k % sh_n == sh_i]
    for cv, arch, nl, hid, ep, ds, sd in mine:
        prepare_gnn_cache(
            GnnConfig(
                dataset=ds,
                seed=sd,
                device=device,
                cache_version=cv,
                architecture=arch,
                n_layers=nl,
                hidden_dim=hid,
                epochs=ep,
                fit_on="train",
                with_oof=True,
                archived_training_order=True,
            )
        )
        print(f"[build {sh_i}/{sh_n}] {cv} {ds} seed{sd:03d} (ep={ep}) ready", flush=True)


def score_epoch_damping_contraction(
    datasets: list[str],
    seeds: list[int],
    output_csv: Path,
) -> None:
    """Score IS, OOF, and same-split Feature-only contraction across epochs (Fig 8a,b, Table S20)."""
    rows: list[dict[str, object]] = []
    for ds in datasets:
        metric, task = metric_and_task(ds)
        clf = task == "classification"
        for seed in seeds:
            split = load_split(ds, seed)
            y = load_labels(ds, split).astype(np.float64)
            tr = (split["split"] == "train").to_numpy()
            te = (split["split"] == "test").to_numpy()
            x = preprocess_manual(load_features("all", ds, split)[0], tr).astype(np.float64)
            pred_feat = closed_form_ridge(x[tr], y[tr], x[te], alpha=DEFAULT_RIDGE_ALPHA)
            if clf:
                pred_feat = np.clip(pred_feat, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            off_feat = float(score_metric(y[te], pred_feat, metric))
            loss_feat = float(np.mean((y[te] - pred_feat) ** 2)) if clf else float(np.mean(np.abs(y[te] - pred_feat)))

            for arch_name, cv, _, _, _, ep in EPOCH_SWEEP_GRID:
                cache_file = GNN_CACHE_ROOT / cv / f"{ds}_seed{seed:03d}.npz"
                if not cache_file.exists():
                    continue
                _, oof, fin = load_gnn_cache(cv, ds, seed, split, require_oof=True, fit_on="train")
                p = fin.astype(np.float64)
                q = oof.astype(np.float64)
                if clf:
                    p = np.clip(p, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                    q = np.clip(q, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)

                r_is = y[tr] - p[tr]
                r_oof = y[tr] - q[tr]
                corr = closed_form_ridge(
                    x[tr], np.column_stack([r_is, r_oof]), x[te], alpha=DEFAULT_RIDGE_ALPHA
                )
                c_is, c_oof = corr[:, 0], corr[:, 1]
                pred_is = apply_additive(p[te], c_is.astype(np.float32), 1.0, task)
                pred_oof = apply_additive(p[te], c_oof.astype(np.float32), 1.0, task)

                rms_is = float(np.sqrt(np.mean(r_is**2)))
                rms_oof = float(np.sqrt(np.mean(r_oof**2)))
                norm_is = float(np.sqrt(np.mean(c_is**2)))
                norm_oof = float(np.sqrt(np.mean(c_oof**2)))

                def loss_fn(arr: np.ndarray) -> float:
                    return float(np.mean((y[te] - arr) ** 2)) if clf else float(np.mean(np.abs(y[te] - arr)))

                rows.append(
                    {
                        "arch": arch_name,
                        "cache_version": cv,
                        "epochs": ep,
                        "dataset": ds,
                        "seed": seed,
                        "task": task,
                        "metric": metric,
                        "rms_is": rms_is,
                        "rms_oof": rms_oof,
                        "rms_ratio": rms_is / max(rms_oof, 1e-12),
                        "norm_c_is": norm_is,
                        "norm_c_oof": norm_oof,
                        "norm_c_ratio": norm_is / max(norm_oof, 1e-12),
                        "loss_gnn": loss_fn(p[te]),
                        "loss_is": loss_fn(pred_is),
                        "loss_oof": loss_fn(pred_oof),
                        "loss_feat": loss_feat,
                        "off_gnn": float(score_metric(y[te], p[te], metric)),
                        "off_is": float(score_metric(y[te], pred_is, metric)),
                        "off_oof": float(score_metric(y[te], pred_oof, metric)),
                        "off_feat": off_feat,
                    }
                )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def run_k_fold_sensitivity(
    datasets: list[str],
    seeds: list[int],
    device: str,
    output_csv: Path,
) -> None:
    """Evaluate K in {3, 5, 10} OOF cross-fitting fold-count sensitivity (Table S23)."""
    import torch

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, int, int]] = set()
    if output_csv.exists():
        prev = pd.read_csv(output_csv)
        done = {(r.dataset, int(r.seed), int(r.K)) for r in prev.itertuples()}

    for ds in datasets:
        metric, task = metric_and_task(ds)
        clf = task == "classification"
        for seed in seeds:
            sp = load_split(ds, seed)
            y = load_labels(ds, sp).astype(np.float32)
            spl = sp["split"].to_numpy()
            trm = np.isin(spl, ("train", "valid"))
            tem = spl == "test"
            tri, tei = np.flatnonzero(trm), np.flatnonzero(tem)
            graphs = [_mol_to_graph(s, v) for s, v in zip(sp["drug"], y)]
            feats = preprocess_manual(load_features("all", ds, sp)[0], trm)
            _, _, fint = load_gnn_cache("gcn_tv", ds, seed, sp, require_oof=False, fit_on="trainval")
            fint = fint.astype(np.float32).copy()
            if clf:
                np.clip(fint, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS, out=fint)

            for k_folds in (3, 5, 10):
                if (ds, seed, k_folds) in done:
                    continue
                torch.manual_seed(seed)
                np.random.seed(seed)
                torch.use_deterministic_algorithms(True, warn_only=True)
                cfg = GnnConfig(dataset=ds, seed=seed, fit_on="trainval", oof_folds=k_folds, device=device)
                oof = np.full(len(y), np.nan, np.float32)
                test_fold = []
                for fit_pos, hold_pos in _splitter(y[trm], task, seed, k_folds).split(
                    np.zeros(int(trm.sum())), y[trm]
                ):
                    model = _fit_model(graphs, tri[fit_pos], cfg, task)
                    oof[tri[hold_pos]] = _predict(model, graphs, tri[hold_pos], cfg, task)
                    test_fold.append(_predict(model, graphs, tei, cfg, task))
                ens_test = np.mean(test_fold, axis=0)
                if clf:
                    np.clip(oof, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS, out=oof)
                    np.clip(ens_test, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS, out=ens_test)
                resid = residual_target(y[trm], oof[trm])
                corr = ridge_corrector(feats, trm, resid, DEFAULT_RIDGE_ALPHA, seed + 101)[1]
                pred_full = apply_additive(fint, corr, 1.0, task)
                base_ens = fint.copy()
                base_ens[tei] = ens_test
                pred_ens = apply_additive(base_ens, corr, 1.0, task)
                row = {
                    "dataset": ds,
                    "seed": seed,
                    "K": k_folds,
                    "n_train": int(trm.sum()),
                    "metric": metric,
                    "task": task,
                    "recap": float(score_metric(y[tem], pred_full[tem], metric)),
                    "recap_ens": float(score_metric(y[tem], pred_ens[tem], metric)),
                }
                pd.DataFrame([row]).to_csv(output_csv, mode="a", header=not output_csv.exists(), index=False)


def run_grouped_entity_oof_check(seeds: list[int], device: str, output_csv: Path) -> None:
    """Check canonical-molecule-grouped internal OOF folds on BBB, CL-Hepato, and PPBR."""
    import torch

    rows: list[dict[str, object]] = []
    for ds in GROUPED_OOF_DATASETS:
        metric, task = metric_and_task(ds)
        clf = task == "classification"
        for seed in seeds:
            sp = load_split(ds, seed)
            y = load_labels(ds, sp).astype(np.float32)
            tv = sp["split"].isin(["train", "valid"]).to_numpy()
            te = ~tv
            tv_idx = np.flatnonzero(tv)
            graphs = [_mol_to_graph(s, v) for s, v in zip(sp["drug"], y)]
            cfg = GnnConfig(dataset=ds, seed=seed, fit_on="trainval", device=device)

            torch.manual_seed(seed)
            m_full = _fit_model(graphs, tv_idx, cfg, task)
            p = _predict(m_full, graphs, np.arange(len(y)), cfg, task).astype(np.float64)

            canons = np.array(
                [
                    Chem.MolToSmiles(Chem.MolFromSmiles(str(s)), isomericSmiles=True)
                    for s in sp["drug"].iloc[tv_idx]
                ]
            )
            q_grp = np.full(len(y), np.nan, dtype=np.float64)
            for tr_pos, ho_pos in GroupKFold(n_splits=3).split(tv_idx, y[tv_idx], groups=canons):
                torch.manual_seed(seed)
                m_f = _fit_model(graphs, tv_idx[tr_pos], cfg, task)
                q_grp[tv_idx[ho_pos]] = _predict(m_f, graphs, tv_idx[ho_pos], cfg, task)

            q_row = np.full(len(y), np.nan, dtype=np.float64)
            for tr_pos, ho_pos in _splitter(y[tv], task, seed, 3).split(np.zeros(len(tv_idx)), y[tv]):
                torch.manual_seed(seed)
                m_f = _fit_model(graphs, tv_idx[tr_pos], cfg, task)
                q_row[tv_idx[ho_pos]] = _predict(m_f, graphs, tv_idx[ho_pos], cfg, task)

            if clf:
                p = np.clip(p, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                q_grp = np.clip(q_grp, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
                q_row = np.clip(q_row, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)

            x = preprocess_manual(load_features("all", ds, sp)[0], tv).astype(np.float64)
            yf = y.astype(np.float64)
            corr = closed_form_ridge(
                x[tv],
                np.column_stack([yf[tv] - p[tv], yf[tv] - q_row[tv], yf[tv] - q_grp[tv]]),
                x[te],
                alpha=DEFAULT_RIDGE_ALPHA,
            )
            rows.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "metric": metric,
                    "gric_is": float(
                        score_metric(yf[te], apply_additive(p[te], corr[:, 0].astype(np.float32), 1.0, task), metric)
                    ),
                    "gric_oof_row": float(
                        score_metric(yf[te], apply_additive(p[te], corr[:, 1].astype(np.float32), 1.0, task), metric)
                    ),
                    "gric_oof_grouped": float(
                        score_metric(yf[te], apply_additive(p[te], corr[:, 2].astype(np.float32), 1.0, task), metric)
                    ),
                }
            )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def train_grover_controls(
    upstream_dir: Path,
    checkpoint_path: Path,
    raw_dir: Path,
    output_dir: Path,
    assays: tuple[str, ...],
    models: tuple[str, ...],
    seeds: list[int],
    device: str,
) -> None:
    """Train six Biogen GROVER IS/OOF and wall-clock timing controls from official source."""
    import torch
    from torch.utils.data import DataLoader

    path = upstream_dir.resolve()
    commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if commit != GROVER_COMMIT_PIN:
        raise ValueError(f"Expected GROVER commit {GROVER_COMMIT_PIN}, got {commit}.")
    with checkpoint_path.open("rb") as fh:
        if hashlib.file_digest(fh, "sha256").hexdigest() != GROVER_WEIGHT_SHA:
            raise ValueError("SHA-256 mismatch on GROVERbase checkpoint.")
    sys.path.insert(0, str(path))

    from grover.data import MolCollator, MoleculeDatapoint, MoleculeDataset
    from grover.util.parsing import add_finetune_args
    from grover.util.utils import build_lr_scheduler, build_model, build_optimizer
    from task.train import train as grover_train_epoch

    def make_settings(pretrained_ckpt: dict[str, object], fusion: bool, use_cuda: bool) -> argparse.Namespace:
        ap = argparse.ArgumentParser()
        add_finetune_args(ap)
        ns = ap.parse_args([])
        vars(ns).update(vars(pretrained_ckpt["args"]))
        vars(ns).update(
            cuda=use_cuda,
            dataset_type="regression",
            features_only=False,
            features_generator=None,
            features_dim=200 if fusion else 0,
            features_size=200 if fusion else 0,
            self_attention=False,
            num_tasks=1,
            output_size=1,
            parser_name="finetune",
            ffn_hidden_size=200,
            ffn_num_layers=2,
            dropout=0.1,
            embedding_output_type="atom",
            bond_drop_rate=0,
            batch_size=8,
            no_cache=False,
            epochs=60,
            warmup_epochs=2.0,
            max_lr=1e-4,
            init_lr=1e-5,
            final_lr=1e-5,
            fine_tune_coff=1.0,
            weight_decay=1e-7,
            distinct_init=False,
            dist_coff=0.1,
        )
        return ns

    def build_dataset(
        smiles: np.ndarray,
        targets: np.ndarray,
        indices: np.ndarray,
        ns: argparse.Namespace,
        feats: np.ndarray | None = None,
    ) -> object:
        return MoleculeDataset(
            [
                MoleculeDatapoint(
                    line=[str(smiles[i]), str(float(t))],
                    args=ns,
                    features=None if feats is None else feats[i],
                )
                for i, t in zip(indices, targets)
            ]
        )

    @torch.no_grad()
    def infer_grover(model: object, data: object, ns: argparse.Namespace, cache: dict[object, object], mean: float, sd: float) -> np.ndarray:
        model.eval()
        dl = DataLoader(data, batch_size=1, shuffle=False, num_workers=0, collate_fn=MolCollator(shared_dict=cache, args=ns))
        preds = [
            model(batch, f_b).detach().cpu().numpy().reshape(-1) * sd + mean
            for _, batch, f_b, _, _ in dl
        ]
        return np.concatenate(preds)

    def fit_grover_once(
        smiles: np.ndarray,
        y: np.ndarray,
        fit: np.ndarray,
        valid: np.ndarray,
        predict_at: np.ndarray,
        ns: argparse.Namespace,
        feats: np.ndarray | None,
        opt_seed: int,
    ) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        random.seed(opt_seed)
        np.random.seed(opt_seed)
        torch.manual_seed(opt_seed)
        ns = copy(ns)
        ns.train_data_size = len(fit)
        mean, sd = float(y[fit].mean()), float(y[fit].std())
        trainset = build_dataset(smiles, (y[fit] - mean) / sd, fit, ns, feats)
        validset = build_dataset(smiles, np.zeros(len(valid)), valid, ns, feats)
        model = build_model(ns)
        state = model.state_dict()
        pretrained_sd = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
        state.update({k: v for k, v in pretrained_sd.items() if k in state and state[k].shape == v.shape})
        model.load_state_dict(state)
        model.to(device)
        cache: dict[object, object] = {}
        train_dl = DataLoader(trainset, batch_size=ns.batch_size, shuffle=True, num_workers=0, collate_fn=MolCollator(shared_dict=cache, args=ns))
        opt = build_optimizer(model, ns)
        sched = build_lr_scheduler(opt, ns)
        loss_fn = model.get_loss_func(ns)
        best, best_ep, steps = np.inf, -1, 0
        with tempfile.TemporaryFile() as best_buf:
            for ep in range(ns.epochs):
                steps, _ = grover_train_epoch(ep, model, train_dl, loss_fn, opt, sched, cache, ns, n_iter=steps)
                mse = float(np.mean((y[valid] - infer_grover(model, validset, ns, cache, mean, sd)) ** 2))
                if mse < best:
                    best, best_ep = mse, ep
                    best_buf.seek(0)
                    torch.save(model.state_dict(), best_buf)
                if ep + 1 >= 30 and ep - best_ep >= 20:
                    break
            elapsed = time.perf_counter() - t0
            best_buf.seek(0)
            model.load_state_dict(torch.load(best_buf, map_location=device, weights_only=True))
        out_ds = build_dataset(smiles, np.zeros(len(predict_at)), predict_at, ns, feats)
        return infer_grover(model, out_ds, ns, cache, mean, sd), elapsed

    for assay in assays:
        tables = [
            pd.read_csv(
                fetch_verified_file(
                    raw_dir,
                    f"ADME_{assay}_{sp}.csv",
                    BIOGEN_MPNN_URL + f"ADME_{assay}_{sp}.csv",
                    BIOGEN_MPNN_SHA256[f"ADME_{assay}_{sp}.csv"],
                )
            )
            for sp in ("train", "test")
        ]
        frame = pd.concat(tables, ignore_index=True)
        smiles = frame["smiles"].to_numpy(dtype=str)
        ids = np.array([canonical_smiles(s) for s in smiles], dtype=str)
        y = frame["activity"].to_numpy(dtype=np.float64)
        n_train = len(tables[0])
        test_idx = np.arange(n_train, len(y))
        assay_npz = output_dir / "assays" / f"{assay}.npz"
        if not assay_npz.exists():
            assay_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(assay_npz, x=build_feature_matrix(smiles), y=y, canonical=ids)

        for model_name in models:
            pretrained_obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            ns = make_settings(pretrained_obj, model_name == "grover_fusion", device == "cuda")
            del pretrained_obj
            x200 = None
            if model_name == "grover_fusion":
                ns_f = copy(ns)
                ns_f.features_generator = ["rdkit_2d_normalized"]
                ds_f = build_dataset(smiles, np.zeros(len(smiles)), np.arange(len(smiles)), ns_f)
                x200 = np.array([pt.features for pt in ds_f], dtype=np.float32)

            for seed in seeds:
                cell_key = Path(model_name) / assay / f"seed_{seed:03d}"
                jobs_csv = output_dir / "jobs" / cell_key / "times.csv"
                if jobs_csv.exists():
                    continue
                rows_ord = list(range(n_train))
                random.Random(seed).shuffle(rows_ord)
                tr_p, va_p, unused = np.split(np.asarray(rows_ord), [int(0.8 * n_train), int(0.9 * n_train)])
                readout_p = unused[~np.isin(ids[unused], ids[np.r_[tr_p, va_p]])]
                fit = np.union1d(tr_p, readout_p)
                valid = va_p[~np.isin(ids[va_p], ids[fit])]
                folds = [
                    (fit[a], fit[b])
                    for a, b in GroupKFold(3, shuffle=True, random_state=20261115 + seed).split(fit, groups=ids[fit])
                ]
                q = np.full(len(y), np.nan)
                cov = np.zeros(len(y), dtype=int)
                timings = []
                p_all, _ = fit_grover_once(smiles, y, fit, valid, np.arange(len(y)), ns, x200, seed)
                _, sec_rep = fit_grover_once(smiles, y, fit, valid, valid, ns, x200, seed + 100)
                timings.append(("repeat_FR", None, sec_rep))
                for fold_i, (tr_f, ho_f) in enumerate(folds):
                    q[ho_f], sec_f = fit_grover_once(smiles, y, tr_f, valid, ho_f, ns, x200, seed)
                    cov[ho_f] += 1
                    timings.append(("oof", fold_i, sec_f))
                for rel, payload in (
                    (output_dir / "bank" / cell_key / "predictions.npz", {"pred__A0__native": p_all}),
                    (output_dir / "bank" / cell_key / "oof_assembly.npz", {"fr": fit, "q": q, "coverage": cov}),
                    (output_dir / "test" / cell_key / "predictions.npz", {"test_indices": test_idx, "canonical": ids[test_idx], "y": y[test_idx]}),
                ):
                    rel.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(rel, **payload)
                jobs_csv.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(
                    [
                        {
                            "base": model_name,
                            "assay": assay,
                            "seed": seed,
                            "kind": kind,
                            "fold": fold_v,
                            "training_validation_seconds": sec,
                            "status": "complete",
                            "exit_code": 0,
                            "audited": True,
                        }
                        for kind, fold_v, sec in timings
                    ]
                ).to_csv(jobs_csv, index=False)


def score_grover_controls(
    bank_dir: Path,
    assays_dir: Path,
    test_dir: Path,
    jobs_path: Path,
    output_csv: Path,
) -> None:
    """Score Biogen GROVER IS/OOF MAE differences and wall-clock training-time ratios."""
    jobs = (
        pd.concat([pd.read_csv(p) for p in sorted(jobs_path.glob("*/*/seed_*/times.csv"))], ignore_index=True)
        if jobs_path.is_dir()
        else pd.read_csv(jobs_path)
    )
    rows = []
    for model_name in GROVER_MODELS:
        for assay in GROVER_ASSAYS:
            with np.load(assays_dir / f"{assay}.npz", allow_pickle=False) as z:
                raw, y, ids = z["x"], z["y"], z["canonical"]
            losses, test_order = [], None
            for seed in range(1, 6):
                key = Path(model_name) / assay / f"seed_{seed:03d}"
                with np.load(bank_dir / key / "oof_assembly.npz", allow_pickle=False) as z:
                    fit, q = z["fr"], z["q"]
                with np.load(bank_dir / key / "predictions.npz", allow_pickle=False) as z:
                    p = z["pred__A0__native"]
                with np.load(test_dir / key / "predictions.npz", allow_pickle=False) as z:
                    test_order = z["test_indices"]
                x = ManualPreprocessor().fit(raw[fit]).transform(raw).astype(np.float64)
                corr = Ridge(alpha=DEFAULT_RIDGE_ALPHA, solver="cholesky").fit(
                    x[fit], np.column_stack([y[fit] - p[fit], y[fit] - q[fit]])
                ).predict(x[test_order])
                losses.append(np.abs((p[test_order] - y[test_order])[:, None] + corr))

            by_mol = np.mean(losses, axis=0)
            centers = by_mol.mean(axis=0)
            _, cluster = np.unique(ids[test_order], return_inverse=True)
            counts = np.bincount(cluster)
            draws = np.random.RandomState(20261115).multinomial(
                len(counts), np.ones(len(counts)) / len(counts), size=2000
            )
            sums = np.stack([np.bincount(cluster, weights=col) for col in by_mol.T], axis=1)
            totals = draws @ sums
            lo, hi = np.percentile(totals[:, 1] / totals[:, 0] - 1.0, [2.5, 97.5])

            t_sub = jobs[
                (jobs["base"] == model_name)
                & (jobs["assay"] == assay)
                & jobs["kind"].isin(["repeat_FR", "oof"])
            ]
            time_ratio = float(
                t_sub["training_validation_seconds"].sum()
                / t_sub.loc[t_sub["kind"] == "repeat_FR", "training_validation_seconds"].sum()
            )
            rows.append(
                (
                    model_name,
                    assay,
                    float(centers[0]),
                    float(centers[1]),
                    float(centers[1] / centers[0] - 1.0),
                    float(lo),
                    float(hi),
                    time_ratio,
                )
            )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rows,
        columns=[
            "base",
            "assay",
            "is_mae",
            "oof_mae",
            "relative_mae_change",
            "ci_low",
            "ci_high",
            "training_time_ratio",
        ],
    ).to_csv(output_csv, index=False)


def run_cholesky_vs_lbfgs_solver(
    datasets: list[str],
    seeds: list[int],
    cache_version: str,
    residual_source: str,
    output_csv: Path,
) -> None:
    """Verify numerical agreement between Cholesky ridge and float64 L-BFGS (Table S24)."""
    import torch

    torch.set_num_threads(1)
    rows: list[dict[str, object]] = []
    for ds in datasets:
        _, task = metric_and_task(ds)
        clf = task == "classification"
        for seed in seeds:
            split = load_split(ds, seed)
            fit = split["split"].isin(["train", "valid"]).to_numpy()
            test = split["split"].eq("test").to_numpy()
            y = load_labels(ds, split).astype(np.float64)
            _, oof, p = load_gnn_cache(
                cache_version, ds, seed, split, require_oof=(residual_source == "oof"), fit_on="trainval"
            )
            scores = (oof if residual_source == "oof" else p).astype(np.float64)
            if clf:
                scores = np.clip(scores, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            x = preprocess_manual(load_features("all", ds, split)[0], fit).astype(np.float64)
            target = (y - scores)[fit]

            t0 = time.perf_counter()
            ridge = Ridge(alpha=DEFAULT_RIDGE_ALPHA, solver="cholesky").fit(x[fit], target)
            ref_fit = ridge.predict(x[fit])
            ridge_sec = time.perf_counter() - t0

            xt = torch.from_numpy(x[fit])
            yt = torch.from_numpy(target)
            w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
            b = torch.tensor(float(target.mean()), dtype=torch.float64, requires_grad=True)
            opt = torch.optim.LBFGS(
                [w, b],
                lr=1.0,
                max_iter=5000,
                max_eval=10000,
                tolerance_grad=1e-8,
                tolerance_change=1e-15,
                line_search_fn="strong_wolfe",
            )

            def closure() -> torch.Tensor:
                opt.zero_grad()
                loss_val = ((xt @ w + b - yt) ** 2).sum() + DEFAULT_RIDGE_ALPHA * (w * w).sum()
                loss_val.backward()
                return loss_val

            t0 = time.perf_counter()
            opt.step(closure)
            loss_torch = float(closure().detach())
            torch_sec = time.perf_counter() - t0
            grad_inf = max(float(w.grad.abs().max()), float(b.grad.abs()))
            pred_fit = (xt @ w + b).detach().numpy()
            ref_loss = float(np.sum((ref_fit - target) ** 2) + DEFAULT_RIDGE_ALPHA * np.sum(ridge.coef_**2))
            w_np, b_f = w.detach().numpy(), float(b.detach())
            test_err = float(np.max(np.abs(x[test] @ w_np + b_f - ridge.predict(x[test]))))
            rel_obj = abs(loss_torch - ref_loss) / max(1.0, abs(ref_loss))
            rows.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "residual_source": residual_source,
                    "objective": loss_torch,
                    "ridge_objective": ref_loss,
                    "relative_objective_difference": rel_obj,
                    "gradient_inf": grad_inf,
                    "iterations": int(opt.state[w]["n_iter"]),
                    "function_evaluations": int(opt.state[w]["func_evals"]),
                    "max_prediction_error": float(np.max(np.abs(pred_fit - ref_fit))),
                    "test_correction_max_error": test_err,
                    "torch_seconds": torch_sec,
                    "ridge_seconds": ridge_sec,
                    "alpha": DEFAULT_RIDGE_ALPHA,
                }
            )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def run_gradient_linear_comparison(
    datasets: list[str],
    seeds: list[int],
    cache_version: str,
    device_str: str,
    output_csv: Path,
) -> None:
    """Compare closed-form Cholesky ridge against regularized mini-batch gradient-trained linear readouts (R3.6 / Table S21)."""
    import torch

    torch.set_num_threads(4)
    device = torch.device(device_str)
    wd_grid = (0.01, 0.1, 0.3, 1.0, 3.0, 10.0)
    rows: list[dict[str, object]] = []

    def train_minibatch_multi_wd(
        x_tr_t: torch.Tensor,
        y_tr_t: torch.Tensor,
        x_ev_t: torch.Tensor,
        wds: tuple[float, ...],
        epochs: int,
        seed_val: int,
        x_va_t: torch.Tensor | None = None,
        y_va_t: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, list[int], list[float]]:
        torch.manual_seed(seed_val)
        n_tr, d = x_tr_t.shape
        k_w = len(wds)
        w_param = torch.zeros((d, k_w), dtype=torch.float32, device=device, requires_grad=True)
        b_param = torch.full((k_w,), float(y_tr_t.mean().item()), dtype=torch.float32, device=device, requires_grad=True)
        wd_t = torch.tensor(wds, dtype=torch.float32, device=device)
        opt = torch.optim.Adam([w_param, b_param], lr=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed_val)
        best_va = np.full(k_w, np.inf, dtype=np.float64)
        best_ep = [epochs] * k_w
        best_w = torch.zeros_like(w_param)
        best_b = b_param.detach().clone()
        for ep in range(1, epochs + 1):
            perm = torch.randperm(n_tr, generator=gen, device=device)
            for idx_start in range(0, n_tr, 256):
                sl = perm[idx_start : idx_start + 256]
                opt.zero_grad(set_to_none=True)
                pred_b = x_tr_t[sl] @ w_param + b_param
                mse_k = ((pred_b - y_tr_t[sl, None]) ** 2).mean(dim=0)
                reg_k = wd_t * (w_param ** 2).sum(dim=0)
                (mse_k + reg_k).sum().backward()
                opt.step()
            sched.step()
            if x_va_t is not None and y_va_t is not None:
                with torch.no_grad():
                    va_mse_k = ((x_va_t @ w_param + b_param - y_va_t[:, None]) ** 2).mean(dim=0).double().cpu().numpy()
                for j in range(k_w):
                    if va_mse_k[j] < best_va[j]:
                        best_va[j] = float(va_mse_k[j])
                        best_ep[j] = ep
                        best_w[:, j] = w_param[:, j].detach()
                        best_b[j] = b_param[j].detach()
        use_w = best_w if x_va_t is not None else w_param.detach()
        use_b = best_b if x_va_t is not None else b_param.detach()
        with torch.no_grad():
            out_ev = (x_ev_t @ use_w + use_b).double().cpu().numpy()
        return out_ev, best_ep, best_va.tolist()

    for ds in datasets:
        metric, task = metric_and_task(ds)
        clf = task == "classification"
        sp0 = load_split(ds, seeds[0]).sort_values(["source", "source_row_id"]).reset_index(drop=True)
        sp0_mi = pd.MultiIndex.from_frame(sp0[["source", "source_row_id"]])
        x_raw_ds = load_features("all", ds, sp0)[0]
        y_ds = load_labels(ds, sp0).astype(np.float64)
        for seed in seeds:
            split = load_split(ds, seed)
            order = sp0_mi.get_indexer(pd.MultiIndex.from_frame(split[["source", "source_row_id"]]))
            x_raw_seed = x_raw_ds[order]
            tr_only = split["split"].eq("train").to_numpy()
            va_only = split["split"].eq("valid").to_numpy()
            fit = tr_only | va_only
            test = split["split"].eq("test").to_numpy()
            y = y_ds[order]
            _, _, p = load_gnn_cache(cache_version, ds, seed, split, require_oof=False, fit_on="trainval")
            scores = p.astype(np.float64)
            if clf:
                scores = np.clip(scores, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)
            x_tv = preprocess_manual(x_raw_seed, fit).astype(np.float64)
            x_tr_prep = preprocess_manual(x_raw_seed, tr_only).astype(np.float64)
            target = y - scores

            # 1. Exact closed-form Cholesky ridge (lambda = 3000)
            t0 = time.perf_counter()
            c_chol = closed_form_ridge(x_tv[fit], target[fit], x_tv[test], alpha=DEFAULT_RIDGE_ALPHA)
            chol_sec = time.perf_counter() - t0
            pred_chol = apply_additive(scores[test], c_chol.astype(np.float32), 1.0, task).astype(np.float64)

            # 2. Validation-tuned mini-batch Adam linear layer (grid over wd + early stopping on valid)
            x_tr_t = torch.tensor(x_tr_prep[tr_only], dtype=torch.float32, device=device)
            y_tr_t = torch.tensor(target[tr_only], dtype=torch.float32, device=device)
            x_va_t = torch.tensor(x_tr_prep[va_only], dtype=torch.float32, device=device)
            y_va_t = torch.tensor(target[va_only], dtype=torch.float32, device=device)
            t0 = time.perf_counter()
            _, ep_list, va_list = train_minibatch_multi_wd(
                x_tr_t, y_tr_t, x_va_t, wd_grid, epochs=80, seed_val=2000 * seed + 13, x_va_t=x_va_t, y_va_t=y_va_t
            )
            best_j = int(np.argmin(va_list))
            sel_wd, sel_ep = float(wd_grid[best_j]), int(ep_list[best_j])

            # 3. Refit both matched-penalty (3000 / n_fit) and validation-selected wd on fit = train+valid
            x_fit_t = torch.tensor(x_tv[fit], dtype=torch.float32, device=device)
            y_fit_t = torch.tensor(target[fit], dtype=torch.float32, device=device)
            x_te_tv_t = torch.tensor(x_tv[test], dtype=torch.float32, device=device)
            t_m0 = time.perf_counter()
            c_mb_matched_arr, _, _ = train_minibatch_multi_wd(
                x_fit_t, y_fit_t, x_te_tv_t, (DEFAULT_RIDGE_ALPHA / float(fit.sum()),), epochs=100, seed_val=1000 * seed + 7
            )
            mb_matched_sec = time.perf_counter() - t_m0
            c_mb_matched = c_mb_matched_arr[:, 0]

            c_mb_tuned_arr, _, _ = train_minibatch_multi_wd(
                x_fit_t, y_fit_t, x_te_tv_t, (sel_wd,), epochs=max(20, sel_ep), seed_val=3000 * seed + 19
            )
            mb_tuned_sec = time.perf_counter() - t0 - mb_matched_sec
            c_mb_tuned = c_mb_tuned_arr[:, 0]
            pred_mb_matched = apply_additive(scores[test], c_mb_matched.astype(np.float32), 1.0, task).astype(np.float64)
            pred_mb_tuned = apply_additive(scores[test], c_mb_tuned.astype(np.float32), 1.0, task).astype(np.float64)

            def loss_fn(arr: np.ndarray) -> float:
                return float(np.mean((y[test] - arr) ** 2)) if clf else float(np.mean(np.abs(y[test] - arr)))

            rows.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "task": task,
                    "metric": metric,
                    "n_fit": int(fit.sum()),
                    "off_cholesky": float(score_metric(y[test], pred_chol, metric)),
                    "off_mb_matched": float(score_metric(y[test], pred_mb_matched, metric)),
                    "off_mb_tuned": float(score_metric(y[test], pred_mb_tuned, metric)),
                    "loss_cholesky": loss_fn(pred_chol),
                    "loss_mb_matched": loss_fn(pred_mb_matched),
                    "loss_mb_tuned": loss_fn(pred_mb_tuned),
                    "max_corr_diff_matched": float(np.max(np.abs(c_chol - c_mb_matched))),
                    "sel_wd": sel_wd,
                    "sel_ep": sel_ep,
                    "cholesky_ms": 1000.0 * chol_sec,
                    "mb_matched_ms": 1000.0 * mb_matched_sec,
                    "mb_tuned_ms": 1000.0 * mb_tuned_sec,
                }
            )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def parse_args() -> argparse.Namespace:
    """Parse CLI subcommands."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_p = sub.add_parser("primary-is-vs-oof", help="Direct IS vs 3-fold OOF on primary GCN (Table S19).")
    p_p.add_argument("--cache-version", default="gcn_tv")
    p_p.add_argument("--datasets", default="all")
    p_p.add_argument("--seeds", default="1:6")
    p_p.add_argument("--out", type=Path, default=RESULTS_ROOT / "oof_ablation" / "primary_is_vs_oof.csv")

    p_ep = sub.add_parser("epoch-damping", help="Build or score {10..100}-epoch GCN/D-MPNN contraction (Fig 8, Table S20).")
    p_ep.add_argument("stage", choices=("build", "score"))
    p_ep.add_argument("--datasets", default="all")
    p_ep.add_argument("--seeds", default="0:5")
    p_ep.add_argument("--device", default="cuda:0")
    p_ep.add_argument("--only", default=None)
    p_ep.add_argument("--shard", default="0/1")
    p_ep.add_argument("--out", type=Path, default=RESULTS_ROOT / "oof_ablation" / "epoch_self_damping.csv")

    p_k = sub.add_parser("k-sensitivity", help="Run K in {3, 5, 10} OOF fold sensitivity (Table S23).")
    p_k.add_argument("--datasets", default=",".join(KSENS_DATASETS))
    p_k.add_argument("--seeds", default="1:6")
    p_k.add_argument("--device", default="cuda:0")
    p_k.add_argument("--out", type=Path, default=RESULTS_ROOT / "oof_ablation" / "k_sensitivity.csv")

    p_grp = sub.add_parser("grouped-oof", help="Run canonical-molecule-grouped internal OOF check.")
    p_grp.add_argument("--seeds", default="1:6")
    p_grp.add_argument("--device", default="cpu")
    p_grp.add_argument("--out", type=Path, default=RESULTS_ROOT / "oof_ablation" / "grouped_entity_oof.csv")

    p_gt = sub.add_parser("grover-train", help="Train six Biogen GROVER IS/OOF and timing controls.")
    p_gt.add_argument("--upstream", type=Path, required=True)
    p_gt.add_argument("--checkpoint", type=Path, required=True)
    p_gt.add_argument("--raw-dir", type=Path, default=DATA_ROOT / "biogen_mpnn")
    p_gt.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "grover")
    p_gt.add_argument("--assay", choices=(*GROVER_ASSAYS, "all"), default="all")
    p_gt.add_argument("--model", choices=(*GROVER_MODELS, "all"), default="all")
    p_gt.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 6)))
    p_gt.add_argument("--device", choices=("cuda", "cpu"), default="cuda")

    p_gs = sub.add_parser("grover-score", help="Score trained Biogen GROVER IS/OOF and timing controls.")
    p_gs.add_argument("--bank", type=Path, required=True)
    p_gs.add_argument("--assays", type=Path, required=True)
    p_gs.add_argument("--test-dir", type=Path, required=True)
    p_gs.add_argument("--jobs", type=Path, required=True)
    p_gs.add_argument("--output", type=Path, default=RESULTS_ROOT / "oof_ablation" / "grover_scores.csv")

    p_sol = sub.add_parser("solver", help="Verify Cholesky vs float64 L-BFGS equivalence (Table S21).")
    p_sol.add_argument("--datasets", default="all")
    p_sol.add_argument("--seeds", default="1:6")
    p_sol.add_argument("--cache-version", default="gcn_tv")
    p_sol.add_argument("--residual-source", choices=("is", "oof"), default="is")
    p_sol.add_argument("--output", type=Path, default=RESULTS_ROOT / "oof_ablation" / "solver_agreement.csv")

    p_gl = sub.add_parser("gradient-linear", help="Compare Cholesky ridge vs mini-batch gradient linear layer (Table S21).")
    p_gl.add_argument("--datasets", default="all")
    p_gl.add_argument("--seeds", default="1:6")
    p_gl.add_argument("--cache-version", default="gcn_tv")
    p_gl.add_argument("--device", default="cpu")
    p_gl.add_argument("--output", type=Path, default=RESULTS_ROOT / "oof_ablation" / "gradient_linear_comparison.csv")

    return parser.parse_args()


def main() -> int:
    """Dispatch OOF ablation and solver verification subcommands."""
    args = parse_args()
    if args.command == "primary-is-vs-oof":
        run_primary_is_vs_oof(
            args.cache_version,
            parse_datasets(args.datasets),
            parse_seeds(args.seeds),
            args.out,
        )
    elif args.command == "epoch-damping":
        ds_list = list(ADMET_DATASETS) if args.datasets == "all" else parse_datasets(args.datasets)
        sd_list = parse_seeds(args.seeds)
        if args.stage == "build":
            build_epoch_damping_caches(ds_list, sd_list, args.device, args.only, args.shard)
        else:
            score_epoch_damping_contraction(ds_list, sd_list, args.out)
    elif args.command == "k-sensitivity":
        run_k_fold_sensitivity(
            parse_datasets(args.datasets),
            parse_seeds(args.seeds),
            args.device,
            args.out,
        )
    elif args.command == "grouped-oof":
        run_grouped_entity_oof_check(parse_seeds(args.seeds), args.device, args.out)
    elif args.command == "grover-train":
        assays = GROVER_ASSAYS if args.assay == "all" else (args.assay,)
        models = GROVER_MODELS if args.model == "all" else (args.model,)
        train_grover_controls(
            args.upstream,
            args.checkpoint,
            args.raw_dir,
            args.output_dir,
            assays,
            models,
            args.seeds,
            args.device,
        )
    elif args.command == "grover-score":
        score_grover_controls(args.bank, args.assays, args.test_dir, args.jobs, args.output)
    elif args.command == "solver":
        run_cholesky_vs_lbfgs_solver(
            parse_datasets(args.datasets),
            parse_seeds(args.seeds),
            args.cache_version,
            args.residual_source,
            args.output,
        )
    elif args.command == "gradient-linear":
        run_gradient_linear_comparison(
            parse_datasets(args.datasets),
            parse_seeds(args.seeds),
            args.cache_version,
            args.device,
            args.output,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
