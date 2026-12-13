#!/usr/bin/env python3
"""Reproduce external Biogen/ASAP GCN benchmarks, MoleculeNet curves, and ChemBERTa-77M-MTR.

Manuscript coverage:
    - Main Table 7: 20-epoch GCN and matched readouts (Feature-only, Equal averaging,
      Concat, GRiC) across 11 external Biogen and ASAP OpenADMET regression assays.
    - Main Table 8 & Supplementary Table S19: Fine-tuned ChemBERTa-77M-MTR across all
      22 TDC ADMET endpoints (pure-IS GRiC, Free-gamma, Clipped-gamma, Shrink-gamma,
      LogitOffsetGRiC, Equal averaging, and CLS Concat with paired 95% CIs).
    - Main Figure 7a,b & Supplementary Table S14: Fine-tuned ChemBERTa-77M-MTR across
      all 11 external ADME assays comparing bare ChemBERTa, Feature-only, Equal averaging,
      white-box 384-d CLS Concat, Free-gamma, Shrink-gamma, and score-only GRiC.
    - Supplementary Table S20: Temporal-split scarce unique-molecule adaptation
      (C in {32, 64, 128, full}) of frozen early-campaign ChemBERTa-77M-MTR across nine
      OpenADMET-ExpansionRx regression assays with 2,000-resample Murcko-scaffold 95% CIs.
    - Supplementary Table S25 & Figure 8d: In-sample versus 3-fold out-of-fold residual
      contraction on fine-tuned ChemBERTa-77M-MTR.
    - Supplementary Figure S3: Nested fitting-budget subsampling curves (n in {100, 400, full})
      on MoleculeNet BACE, ClinTox, and SIDER classification tasks.

Subcommands:
    gcn-regression      Run 20-epoch GCN + matched readouts across 11 Biogen/ASAP assays (Table 7).
    moleculenet-budgets Run BACE, ClinTox, and SIDER nested budget curves (Figure S3).
    chemberta           Fine-tune ChemBERTa-77M-MTR and score IS, Equal-avg, Free-gamma, Shrink-gamma,
                        Concat, and OOF across 11 external assays (Figure 7, Tables S14, S25).
    tdc-chemberta       Fine-tune ChemBERTa-77M-MTR across 22 TDC endpoints with paired CIs (Tables 8, S19).
    temporal-chemberta  Adapt frozen early-campaign ChemBERTa-77M-MTR across scarce unique-molecule
                        calibration budgets on 9 OpenADMET-ExpansionRx temporal assays (Table S20).
    biogen-published-chemberta
                        Fine-tune ChemBERTa-77M-MTR on Biogen's exact published train--test splits
                        across 6 log-scale ADME assays matching GROVER splits (Table 9, Table S26).

Example:
    python scripts/reproduce_tab7_fig7_external_chemberta.py gcn-regression --device cuda:0
    python scripts/reproduce_tab7_fig7_external_chemberta.py moleculenet-budgets --device cpu
    python scripts/reproduce_tab7_fig7_external_chemberta.py chemberta --device cuda:0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit, KFold
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from _external_datasets import (
    MOLECULENET_BASE_URL,
    MOLECULENET_SOURCES,
    REGRESSION_SOURCES,
    build_feature_matrix,
    canonical_smiles,
    fetch_verified_file,
    tdc_canonical_identities,
)
from gric import DEFAULT_RIDGE_ALPHA, PROBABILITY_CLIP_EPS
from recap.correction.residual import apply_additive, residual_target
from recap.encoders import gnn
from recap.paths import DATA_ROOT, RESULTS_ROOT
from recap.preprocess.manual import preprocess_encoder, preprocess_manual
from reproduce_tab5_admetai import (
    build_public_external_entries,
    cluster_bootstrap_mae_ci,
    free_gamma_ridge,
    preprocess_tensor,
    ridge_dual_primal,
)

CHEMBERTA_MODEL_ID = "DeepChem/ChemBERTa-77M-MTR"
ASSAY_DISPLAY_NAMES: dict[tuple[str, str], str] = {
    ("asap", "assay_00"): "ASAP HLM",
    ("asap", "assay_01"): "ASAP KSOL",
    ("asap", "assay_02"): "ASAP LogD",
    ("asap", "assay_03"): "ASAP MDR1-MDCKII",
    ("asap", "assay_04"): "ASAP MLM",
    ("biogen", "assay_00"): "Biogen HLM",
    ("biogen", "assay_01"): "Biogen MDR1-MDCK ER",
    ("biogen", "assay_02"): "Biogen Solubility",
    ("biogen", "assay_03"): "Biogen Human PPB",
    ("biogen", "assay_04"): "Biogen Rat PPB",
    ("biogen", "assay_05"): "Biogen RLM",
}


def _train_external_gcn(
    smiles: pd.Series,
    y: np.ndarray,
    fit_idx: np.ndarray,
    seed: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train 3-fold OOF and full-pool 20-epoch GCNs with within-fold target scaling."""
    graphs = [gnn._mol_to_graph(s, 0.0) for s in smiles]
    cfg = gnn.GnnConfig(dataset="external", seed=seed, device=device, epochs=20)
    all_rows = np.arange(len(y))

    def fit_subset(
        tr_rows: np.ndarray,
        eval_rows: np.ndarray,
        return_emb: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        mean, scale = float(y[tr_rows].mean()), float(y[tr_rows].std())
        if scale < 1e-8:
            scale = 1.0
        for g in graphs:
            g.y.zero_()
        for i in tr_rows:
            graphs[i].y.fill_((y[i] - mean) / scale)
        torch.manual_seed(seed)
        model = gnn._fit_model(graphs, tr_rows, cfg, "regression")
        pred = gnn._predict(model, graphs, eval_rows, cfg, "regression").astype(np.float64) * scale + mean
        emb = gnn._embed(model, graphs, eval_rows, cfg) if return_emb else None
        return pred, emb

    q = np.full(len(y), np.nan, dtype=np.float64)
    for tr_rel, ho_rel in KFold(3, shuffle=True, random_state=seed).split(fit_idx):
        q[fit_idx[ho_rel]], _ = fit_subset(fit_idx[tr_rel], fit_idx[ho_rel])
    p, h = fit_subset(fit_idx, all_rows, return_emb=True)
    assert h is not None
    return p, q, h


def run_external_gcn_regression(
    raw_dir: Path,
    graph_dir: Path | None,
    sources: tuple[str, ...],
    assay_filter: str | None,
    seeds: list[int],
    device: str,
    output_csv: Path,
) -> None:
    """Evaluate 20-epoch GCN and matched linear readouts on 11 Biogen/ASAP assays (Table 7)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    tdc_set = tdc_canonical_identities()
    rows: list[dict[str, object]] = []

    for source in sources:
        table = pd.read_csv(fetch_verified_file(raw_dir, *REGRESSION_SOURCES[source]))
        smiles = table["SMILES" if source == "biogen" else "CXSMILES"]
        keys = smiles.map(canonical_smiles)
        overlap = keys.isin(tdc_set).to_numpy()
        assays = (
            list(table.columns[4:])
            if source == "biogen"
            else ["HLM", "KSOL", "LogD", "MDR1-MDCKII", "MLM"]
        )
        features = build_feature_matrix(smiles.to_numpy())
        if source == "biogen":
            groups = [
                MurckoScaffold.MurckoScaffoldSmiles(smiles=k, includeChirality=False) or k
                if k
                else None
                for k in keys
            ]
        else:
            exclusions = json.loads(
                fetch_verified_file(raw_dir, *REGRESSION_SOURCES["exclusions"]).read_text()
            )
        for idx_a, assay in enumerate(assays):
            if assay_filter and assay_filter != assay:
                continue
            y = table[assay].to_numpy(dtype=np.float64)
            usable = np.isfinite(y) & keys.notna().to_numpy()
            if source == "asap":
                test_frame = table[table["Set"] == "Test"]
                for item in exclusions.get(assay, []):
                    row_idx = test_frame.iloc[item["idx"]].name
                    usable[row_idx] = False
                if assay != "LogD":
                    y = np.log10(1.0 + np.maximum(y, 0.0))
            for seed in seeds:
                if source == "biogen":
                    heldout = np.array(
                        [
                            False
                            if k is None
                            else int(hashlib.sha256(f"{k}:{seed}".encode()).hexdigest(), 16) % 100
                            < 20
                            for k in groups
                        ]
                    )
                else:
                    heldout = (table["Set"] == "Test").to_numpy()
                fit = np.flatnonzero(usable & ~heldout)
                test = np.flatnonzero(usable & heldout)
                if graph_dir is not None:
                    npz_file = graph_dir / source / f"assay_{idx_a:02d}" / f"seed_{seed:03d}" / "graph_arrays.npz"
                    with np.load(npz_file, allow_pickle=False) as arr:
                        p, q, h = arr["p_d"], arr["q_d"], arr["h_d"]
                else:
                    p, q, h = _train_external_gcn(smiles, y, fit, seed, device)

                allowed = np.isin(np.arange(len(y)), fit)
                x = preprocess_manual(features, allowed)
                joint = np.column_stack([preprocess_encoder(h, allowed), x])
                preds: dict[str, np.ndarray] = {"gnn": p[test]}
                for name, mat, target in (
                    ("manual", x, y[fit]),
                    ("concat", joint, y[fit]),
                    ("is", x, y[fit] - p[fit]),
                    ("oof", x, y[fit] - q[fit]),
                ):
                    est = Ridge(alpha=DEFAULT_RIDGE_ALPHA).fit(mat[fit], target).predict(mat[test]).astype(np.float64)
                    preds[name] = est + p[test] if name in ("is", "oof") else est
                preds["equal_avg"] = 0.5 * preds["gnn"] + 0.5 * preds["manual"]

                for method, pred_vec in preds.items():
                    for subset, take in (
                        ("official", np.ones(len(test), dtype=bool)),
                        ("exclude_tdc_matches", ~overlap[test]),
                    ):
                        yt, yp = y[test][take], pred_vec[take]
                        rows.append(
                            {
                                "source": source,
                                "assay": assay,
                                "seed": seed,
                                "subset": subset,
                                "method": method,
                                "n_test": int(len(yt)),
                                "mae": float(np.abs(yt - yp).mean()),
                                "rmse": float(np.sqrt(((yt - yp) ** 2).mean())),
                                "spearman": float(spearmanr(yt, yp).statistic),
                            }
                        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def _nested_class_order(indices: np.ndarray, labels: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx_arr = np.asarray(indices, dtype=int)
    classes, counts = np.unique(labels[idx_arr], return_counts=True)
    queues = [rng.permutation(idx_arr[labels[idx_arr] == c]) for c in classes]
    used = np.zeros(len(classes), dtype=int)
    order = []
    for k in range(len(idx_arr)):
        deficit = (k + 1) * counts / len(idx_arr) - used
        deficit[used == counts] = -np.inf
        cls_i = int(np.argmax(deficit))
        order.append(int(queues[cls_i][used[cls_i]]))
        used[cls_i] += 1
    return np.asarray(order, dtype=int)


def _vectorized_auroc(y: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    ranks = rankdata(predictions, axis=-1)
    return (ranks[..., pos].sum(axis=-1) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def run_moleculenet_budgets(
    raw_dir: Path,
    output_dir: Path,
    datasets: list[str],
    seeds: list[int],
    device: str,
) -> None:
    """Evaluate nested MoleculeNet budgets n in {100, 400, full} (Figure S3)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(2)
    output_dir.mkdir(parents=True, exist_ok=True)
    known_tdc = tdc_canonical_identities()
    budgets = ("100", "400", "full")
    policies = ("sum3000", "mean3")
    methods = ("gric", "gric_oof", "gnn", "concat")

    for dataset in datasets:
        fname, smi_col, tgt_col, digest = MOLECULENET_SOURCES[dataset]
        csv_path = fetch_verified_file(raw_dir, fname, MOLECULENET_BASE_URL + fname, digest)
        raw = pd.read_csv(csv_path, usecols=[smi_col, tgt_col])
        cand = pd.DataFrame(
            {
                "drug": raw[smi_col].map(canonical_smiles),
                "y": pd.to_numeric(raw[tgt_col], errors="coerce"),
            }
        ).dropna(subset=["drug"])
        cand = cand[cand["y"].isin([0, 1])].copy()
        conflicts = cand.groupby("drug")["y"].nunique().loc[lambda x: x > 1].index
        frame = cand.loc[~cand["drug"].isin(conflicts)].drop_duplicates("drug").reset_index(drop=True)
        frame["y"] = frame["y"].astype(int)
        frame["scaffold"] = [
            MurckoScaffold.MurckoScaffoldSmiles(smiles=d, includeChirality=False) or f"acyclic:{d}"
            for d in frame["drug"]
        ]

        dev_idx, test_idx = next(
            GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=1729).split(
                frame, groups=frame["scaffold"]
            )
        )
        features = build_feature_matrix(frame["drug"].to_numpy())

        def predict_budget(fit_rows: np.ndarray, seed: int) -> np.ndarray:
            rows = np.r_[fit_rows, test_idx]
            sub = frame.iloc[rows].reset_index(drop=True)
            n_fit = len(fit_rows)
            valid_mask = np.arange(len(rows)) < n_fit
            labels = np.where(valid_mask, sub["y"], 0).astype(np.float32)
            graphs = [gnn._mol_to_graph(s, y_v) for s, y_v in zip(sub["drug"], labels)]
            cfg = gnn.GnnConfig(dataset=dataset, seed=seed, epochs=20, device=device)
            idx_fit = np.arange(n_fit)
            torch.manual_seed(seed)
            q = np.zeros(n_fit, dtype=np.float32)
            for tr_f, ho_f in gnn._oof_splits(cfg, sub, labels, idx_fit, "classification"):
                m_f = gnn._fit_model(graphs, tr_f, cfg, "classification")
                q[ho_f] = gnn._predict(m_f, graphs, ho_f, cfg, "classification")
            m_full = gnn._fit_model(graphs, idx_fit, cfg, "classification")
            p = np.clip(
                gnn._predict(m_full, graphs, np.arange(len(rows)), cfg, "classification"),
                PROBABILITY_CLIP_EPS,
                1.0 - PROBABILITY_CLIP_EPS,
            )
            h = gnn._embed(m_full, graphs, np.arange(len(rows)), cfg)
            manual = preprocess_manual(features[rows], valid_mask)
            joint = np.column_stack([preprocess_encoder(h, valid_mask), manual])
            yf = labels[:n_fit].astype(np.float64)
            out_pols = []
            for alpha in (DEFAULT_RIDGE_ALPHA, 3.0 * n_fit):
                def corr_fn(base_f: np.ndarray) -> np.ndarray:
                    delta = (
                        Ridge(alpha=alpha)
                        .fit(manual[:n_fit], residual_target(yf, base_f))
                        .predict(manual[n_fit:])
                        .astype(np.float32)
                    )
                    return apply_additive(p[n_fit:], delta, 1.0, "classification")

                concat = Ridge(alpha=alpha).fit(joint[:n_fit], yf).predict(joint[n_fit:]).astype(np.float32)
                out_pols.append(
                    [
                        corr_fn(p[:n_fit]),
                        corr_fn(np.clip(q, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS)),
                        p[n_fit:],
                        np.clip(concat, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS),
                    ]
                )
            return np.asarray(out_pols)

        per_seed = []
        for seed in seeds:
            order = _nested_class_order(dev_idx, frame["y"].to_numpy(), seed)
            per_seed.append(
                [predict_budget(order[: int(b)] if b != "full" else order, seed) for b in budgets]
            )
        pred_arr = np.stack(per_seed, axis=1)
        test_frame = frame.iloc[test_idx]
        overlap_mask = test_frame["drug"].isin(known_tdc).to_numpy()

        score_rows, effect_rows = [], []
        for subset, take in (("all", np.ones(len(test_frame), dtype=bool)), ("exclude_tdc", ~overlap_mask)):
            yt = test_frame["y"].to_numpy()[take]
            vals = pred_arr[..., take]
            obs = _vectorized_auroc(yt, vals)
            delta = obs[..., :1] - obs[..., 1:]

            scaf = test_frame["scaffold"].to_numpy()[take]
            groups = [np.flatnonzero(scaf == k) for k in sorted(set(scaf))]
            rng = np.random.default_rng(1729)
            reps = []
            for _ in range(1000):
                draw = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
                if 0 < yt[draw].sum() < len(draw):
                    sc_b = _vectorized_auroc(yt[draw], vals[..., draw])
                    reps.append((sc_b[..., :1] - sc_b[..., 1:]).mean(axis=1))
            boot = np.stack(reps)

            for bi, bud in enumerate(budgets):
                for ri, pol in enumerate(policies):
                    for si, seed in enumerate(seeds):
                        for mi, m_name in enumerate(methods):
                            score_rows.append((dataset, subset, bud, seed, pol, m_name, float(obs[bi, si, ri, mi])))
                    for mi, comp in enumerate(methods[1:]):
                        pairs = [(bud, delta[bi, :, ri, mi], boot[:, bi, ri, mi])]
                        if bud != "full":
                            pairs.append(
                                (
                                    f"{bud}-full",
                                    delta[bi, :, ri, mi] - delta[-1, :, ri, mi],
                                    boot[:, bi, ri, mi] - boot[:, -1, ri, mi],
                                )
                            )
                        for lbl, eff, drw in pairs:
                            lo, hi = np.quantile(drw, [0.025, 0.975])
                            effect_rows.append(
                                (dataset, subset, lbl, pol, comp, float(eff.mean()), float(lo), float(hi), len(drw))
                            )

        pd.DataFrame(
            score_rows, columns=["dataset", "subset", "budget", "seed", "policy", "method", "auroc"]
        ).to_csv(output_dir / f"{dataset}_scores.csv", index=False)
        pd.DataFrame(
            effect_rows,
            columns=["dataset", "subset", "budget", "policy", "comparator", "mean", "ci_lower", "ci_upper", "n_bootstrap"],
        ).to_csv(output_dir / f"{dataset}_contrasts.csv", index=False)


class _ChemBERTaRegressor(nn.Module):
    """RoBERTa SMILES encoder with a scalar linear regression head on CLS."""

    def __init__(self, cfg: object, base_state_dict: dict[str, torch.Tensor]) -> None:
        super().__init__()
        from transformers import AutoModel

        self.enc = AutoModel.from_config(cfg)
        self.enc.load_state_dict(base_state_dict, strict=True)
        self.head = nn.Linear(cfg.hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cls_emb = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        return self.head(cls_emb).squeeze(-1), cls_emb


def _finetune_chemberta(
    cfg: object,
    base_sd: dict[str, torch.Tensor],
    ids_all: torch.Tensor,
    mask_all: torch.Tensor,
    train_idx: np.ndarray,
    y_all: np.ndarray,
    eval_idx: np.ndarray,
    seed: int,
    device: torch.device,
    return_emb: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    y_tr = y_all[train_idx]
    y_mu, y_sd = float(y_tr.mean()), float(y_tr.std() + 1e-8)
    y_tr_t = torch.tensor((y_tr - y_mu) / y_sd, dtype=torch.float32, device=device)
    tr_idx_t = torch.tensor(train_idx, dtype=torch.long, device=device)

    model = _ChemBERTaRegressor(cfg, base_sd).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    model.train()
    n_tr = len(train_idx)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    use_amp = device.type == "cuda"
    for _ in range(20):
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for i in range(0, n_tr, 64):
            idx = tr_idx_t[perm[i : i + 64]]
            yb = y_tr_t[perm[i : i + 64]]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                pred, _ = model(ids_all[idx], mask_all[idx])
                loss = nn.functional.mse_loss(pred, yb)
            loss.backward()
            opt.step()

    model.eval()
    ev_t = torch.tensor(eval_idx, dtype=torch.long, device=device)
    preds, embs = [], []
    with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
        for i in range(0, len(eval_idx), 256):
            idx = ev_t[i : i + 256]
            p, h = model(ids_all[idx], mask_all[idx])
            preds.append(p.float().cpu().numpy())
            if return_emb:
                embs.append(h.float().cpu().numpy())
    p_out = np.concatenate(preds, axis=0).astype(np.float64) * y_sd + y_mu
    if return_emb:
        return p_out, np.concatenate(embs, axis=0).astype(np.float64)
    return p_out


def run_chemberta_benchmark(
    raw_dir: Path,
    b2_inputs: Path | None,
    model_id: str,
    output_dir: Path,
    seeds: list[int],
    device_str: str,
) -> None:
    """Fine-tune ChemBERTa-77M-MTR and score IS, Free-gamma, CLS Concat, and OOF (Fig 7, Tables S14, S22)."""
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device = torch.device(device_str)
    output_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModel.from_pretrained(model_id)
    base_cfg = base_model.config
    base_sd = {k: v.cpu().clone() for k, v in base_model.state_dict().items()}
    del base_model

    if b2_inputs is not None:
        plan = json.loads((b2_inputs / "frozen_plan.json").read_text())["entries"]
        entries = [(idx_e, e) for idx_e, e in enumerate(plan) if int(e["seed"]) in seeds]
        source_data: dict[str, dict[str, object]] = {}
        for src in ("asap", "biogen"):
            idf = pd.read_csv(b2_inputs / f"{src}_identities.csv")
            with np.load(b2_inputs / f"{src}_features.npz", allow_pickle=False) as z:
                x_np = z["x"]
            labels = {
                f"assay_{i:02d}": np.load(b2_inputs / f"{src}_assay_{i:02d}_labels.npy").astype(np.float64)
                for i in range(5 if src == "asap" else 6)
            }
            source_data[src] = {
                "canonical": idf["canonical"].to_numpy(),
                "tdc_overlap": idf["tdc_any_overlap"].to_numpy(dtype=bool),
                "features": x_np,
                "labels": labels,
            }
    else:
        all_entries, source_data = build_public_external_entries(raw_dir, list(range(1, 6)))
        entries = [(idx_e, e) for idx_e, e in enumerate(all_entries) if int(e["seed"]) in seeds]

    ids_src, mask_src, x_raw_t = {}, {}, {}
    for src in ("asap", "biogen"):
        enc = tok(
            source_data[src]["canonical"].tolist(),
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        ids_src[src] = enc["input_ids"].to(device)
        mask_src[src] = enc["attention_mask"].to(device)
        x_np = source_data[src]["features"]
        x_raw_t[src] = torch.tensor(
            np.where(np.isfinite(x_np), x_np, np.nan), dtype=torch.float64, device=device
        )

    rows = []
    pooled: dict[tuple[str, str, str], dict[str, object]] = {}
    for idx_e, entry in entries:
        src, aid, seed = str(entry["source"]), str(entry["assay_id"]), int(entry["seed"])
        label = ASSAY_DISPLAY_NAMES[(src, aid)]
        fit = np.asarray(entry["dev_indices"], dtype=np.int64)
        test = np.asarray(entry["test_indices"], dtype=np.int64)
        y_all = source_data[src]["labels"][aid]
        canons = source_data[src]["canonical"]
        strict_mask = ~source_data[src]["tdc_overlap"][test]

        eval_both = np.concatenate([fit, test])
        res_full = _finetune_chemberta(
            base_cfg,
            base_sd,
            ids_src[src],
            mask_src[src],
            fit,
            y_all,
            eval_both,
            seed=1000 * seed + idx_e,
            device=device,
            return_emb=True,
        )
        assert isinstance(res_full, tuple)
        p_both, h_both = res_full
        p_fit, p_test = p_both[: len(fit)], p_both[len(fit) :]
        h_fit, h_test = h_both[: len(fit)], h_both[len(fit) :]

        q_fit = np.zeros(len(fit), dtype=np.float64)
        for fold_i, (tr_rel, va_rel) in enumerate(KFold(n_splits=3, shuffle=True, random_state=seed).split(fit)):
            q_val = _finetune_chemberta(
                base_cfg,
                base_sd,
                ids_src[src],
                mask_src[src],
                fit[tr_rel],
                y_all,
                fit[va_rel],
                seed=5000 * seed + 100 * idx_e + fold_i,
                device=device,
                return_emb=False,
            )
            assert isinstance(q_val, np.ndarray)
            q_fit[va_rel] = q_val

        fit_t = torch.tensor(fit, dtype=torch.long, device=device)
        test_t = torch.tensor(test, dtype=torch.long, device=device)
        x_std = preprocess_tensor(x_raw_t[src], fit_t, device)
        x_tr, x_te = x_std[fit_t], x_std[test_t]

        h_mu = h_fit.mean(axis=0, keepdims=True)
        h_sd = np.where(h_fit.std(axis=0, keepdims=True) > 1e-12, h_fit.std(axis=0, keepdims=True), 1.0)
        h_tr = torch.tensor((h_fit - h_mu) / h_sd, dtype=torch.float64, device=device)
        h_te = torch.tensor((h_test - h_mu) / h_sd, dtype=torch.float64, device=device)

        y_tr = torch.tensor(y_all[fit], dtype=torch.float64, device=device)
        p_tr = torch.tensor(p_fit, dtype=torch.float64, device=device)
        q_tr = torch.tensor(q_fit, dtype=torch.float64, device=device)
        p_te = torch.tensor(p_test, dtype=torch.float64, device=device)

        pred_feat = ridge_dual_primal(x_tr, y_tr, x_te).cpu().numpy()
        pred_concat = (
            ridge_dual_primal(torch.cat([h_tr, x_tr], dim=1), y_tr, torch.cat([h_te, x_te], dim=1))
            .cpu()
            .numpy()
        )
        c_is_t = ridge_dual_primal(x_tr, y_tr - p_tr, x_te)
        c_oof_t = ridge_dual_primal(x_tr, y_tr - q_tr, x_te)
        pred_gric_is = (p_te + c_is_t).cpu().numpy()
        pred_gric_oof = (p_te + c_oof_t).cpu().numpy()
        pred_fg_t, g_fg = free_gamma_ridge(x_tr, p_tr, y_tr, x_te, p_te)
        pred_fg = pred_fg_t.cpu().numpy()
        g_clip = float(np.clip(g_fg, 0.0, 1.0))
        pred_clip = (g_clip * p_te + ridge_dual_primal(x_tr, y_tr - g_clip * p_tr, x_te)).cpu().numpy()
        rp_tr = ridge_dual_primal(x_tr, p_tr, x_tr)
        sy_tr = (y_tr - y_tr.mean()) - (ridge_dual_primal(x_tr, y_tr, x_tr) - y_tr.mean())
        sp_tr = (p_tr - p_tr.mean()) - (rp_tr - p_tr.mean())
        pc_tr = p_tr - p_tr.mean()
        denom_sh = float((pc_tr @ sp_tr).item()) + 30.0 * float(torch.var(p_tr, unbiased=False).item())
        g_sh = 1.0 + (float((pc_tr @ (sy_tr - sp_tr)).item()) / (denom_sh + 1e-12))
        pred_sh = (g_sh * p_te + ridge_dual_primal(x_tr, y_tr - g_sh * p_tr, x_te)).cpu().numpy()
        pred_eq = 0.5 * p_test + 0.5 * pred_feat

        pred_dir = output_dir / "preds"
        pred_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            pred_dir / f"{src}_{aid}_seed{seed:03d}.npz",
            source=src,
            assay_id=aid,
            assay=label,
            seed=seed,
            n_fit=len(fit),
            canon_test=canons[test].astype(str),
            tdc_overlap_test=(~strict_mask).astype(bool),
            y_test=y_all[test],
            p_test=p_test,
            pred_feat=pred_feat,
            pred_equal_avg=pred_eq,
            pred_concat=pred_concat,
            pred_gric_is=pred_gric_is,
            pred_free_gamma_is=pred_fg,
            pred_clipped_gamma_is=pred_clip,
            pred_shrink_gamma_is=pred_sh,
            pred_gric_oof=pred_gric_oof,
            g_free=g_fg,
            g_sh30=g_sh,
        )

        r_is, r_oof = y_all[fit] - p_fit, y_all[fit] - q_fit
        rms_is, rms_oof = float(np.sqrt(np.mean(r_is**2))), float(np.sqrt(np.mean(r_oof**2)))
        norm_c_is = float(np.sqrt(np.mean(c_is_t.cpu().numpy() ** 2)))
        norm_c_oof = float(np.sqrt(np.mean(c_oof_t.cpu().numpy() ** 2)))

        rp_te = ridge_dual_primal(x_tr, p_tr, x_te).cpu().numpy()
        p_perp = p_test - rp_te
        y_perp = y_all[test] - pred_feat
        gamma_star = float((p_perp @ y_perp) / (p_perp @ p_perp + 1e-12))

        preds = {
            "chemberta": p_test,
            "feature_only": pred_feat,
            "equal_avg": pred_eq,
            "concat": pred_concat,
            "gric_is": pred_gric_is,
            "free_gamma_is": pred_fg,
            "clipped_gamma_is": pred_clip,
            "shrink_gamma_is": pred_sh,
            "gric_oof": pred_gric_oof,
        }
        for subset, keep in (("official", np.ones(len(test), dtype=bool)), ("exclude_tdc_matches", strict_mask)):
            yt = y_all[test][keep]
            for m_name, yp in preds.items():
                y_sub = yp[keep]
                rows.append(
                    {
                        "subset": subset,
                        "source": src,
                        "assay_id": aid,
                        "assay": label,
                        "seed": seed,
                        "n_fit": int(len(fit)),
                        "n_test": int(keep.sum()),
                        "method": m_name,
                        "mae": float(np.mean(np.abs(yt - y_sub))),
                        "rmse": float(np.sqrt(np.mean((yt - y_sub) ** 2))),
                        "spearman": float(spearmanr(yt, y_sub).statistic),
                        "g_free": g_fg,
                        "gamma_star": gamma_star,
                        "rms_is": rms_is,
                        "rms_oof": rms_oof,
                        "rms_ratio": rms_is / (rms_oof + 1e-12),
                        "norm_c_is": norm_c_is,
                        "norm_c_oof": norm_c_oof,
                        "norm_c_ratio": norm_c_is / (norm_c_oof + 1e-12),
                    }
                )
            if subset == "official":
                pk = (src, aid, label)
                if pk not in pooled:
                    pooled[pk] = {"canon": [], "seeds": [], "y": [], "preds": {m: [] for m in preds}}
                pooled[pk]["canon"].extend(canons[test].tolist())
                pooled[pk]["seeds"].extend([int(seed)] * len(yt))
                pooled[pk]["y"].append(yt)
                for m_name, yp in preds.items():
                    pooled[pk]["preds"][m_name].append(yp)

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "chemberta_external.csv", index=False)

    ci_rows = []
    for (src, aid, label), d in sorted(pooled.items()):
        yt = np.concatenate(d["y"])
        p_is = np.concatenate(d["preds"]["gric_is"])
        sub = df[(df["subset"] == "official") & (df["assay"] == label)]
        rec: dict[str, object] = {
            "source": src,
            "assay_id": aid,
            "assay": label,
            "n_fit": float(sub["n_fit"].mean()),
            "n_test": float(sub["n_test"].mean()),
            "rms_ratio": float(sub[sub["method"] == "gric_is"]["rms_ratio"].mean()),
            "norm_c_ratio": float(sub[sub["method"] == "gric_is"]["norm_c_ratio"].mean()),
            "gamma_star": float(sub[sub["method"] == "gric_is"]["gamma_star"].mean()),
        }
        for m_name in (
            "chemberta",
            "feature_only",
            "equal_avg",
            "concat",
            "gric_is",
            "free_gamma_is",
            "clipped_gamma_is",
            "shrink_gamma_is",
            "gric_oof",
        ):
            rec[f"mae_{m_name}"] = float(sub[sub["method"] == m_name]["mae"].mean())
            rec[f"rmse_{m_name}"] = float(sub[sub["method"] == m_name]["rmse"].mean())
            rec[f"rho_{m_name}"] = float(sub[sub["method"] == m_name]["spearman"].mean())
        for ref in ("chemberta", "feature_only", "equal_avg", "concat", "free_gamma_is", "shrink_gamma_is", "gric_oof"):
            pt, lo, hi = cluster_bootstrap_mae_ci(
                d["canon"], yt, p_is, np.concatenate(d["preds"][ref]), seed_ids=d["seeds"]
            )
            rec[f"dmae_vs_{ref}"] = pt
            rec[f"ci_lo_vs_{ref}"] = lo
            rec[f"ci_hi_vs_{ref}"] = hi
        ci_rows.append(rec)

    pd.DataFrame(ci_rows).to_csv(output_dir / "chemberta_summary_ci.csv", index=False)
    print(f"Wrote ChemBERTa results to {output_dir} in {time.time() - t0:.1f}s", flush=True)


def run_tdc_chemberta_benchmark(
    datasets: list[str],
    seeds: list[int],
    model_id: str,
    output_dir: Path,
    device_name: str,
) -> None:
    """Fine-tune ChemBERTa-77M-MTR across 22 TDC ADMET endpoints and evaluate Stage-2 readouts."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from gric import FreeSlopeGRiC, GRiC, LogitOffsetGRiC, PROBABILITY_CLIP_EPS, closed_form_ridge
    from recap.correction.residual import apply_additive
    from recap.data.loaders import load_features, load_labels, load_split, metric_and_task
    from recap.eval.metrics import score_all, score_metric
    from recap.preprocess.manual import preprocess_manual

    device = torch.device(device_name)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    output_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    base_cfg = AutoConfig.from_pretrained(model_id)
    base_model = AutoModel.from_pretrained(model_id)
    base_sd = {k: v.cpu().clone() for k, v in base_model.state_dict().items()}
    del base_model

    class _Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = AutoModel.from_config(base_cfg)
            self.enc.load_state_dict(base_sd, strict=True)
            self.head = nn.Linear(base_cfg.hidden_size, 1)

        def forward(self, x_ids: torch.Tensor, x_msk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h_cls = self.enc(input_ids=x_ids, attention_mask=x_msk).last_hidden_state[:, 0, :]
            return self.head(h_cls).squeeze(-1), h_cls

    rows: list[dict[str, object]] = []
    for ds_i, ds in enumerate(datasets):
        metric, task = metric_and_task(ds)
        clf = task == "classification"
        for seed in seeds:
            sp = load_split(ds, seed).sort_values(["source", "source_row_id"]).reset_index(drop=True)
            y_all = load_labels(ds, sp).astype(np.float64)
            fit_mask = sp["split"].isin(["train", "valid"]).to_numpy()
            te_mask = ~fit_mask
            fit_idx = np.flatnonzero(fit_mask)
            te_idx = np.flatnonzero(te_mask)

            enc = tok(sp["drug"].astype(str).tolist(), padding=True, truncation=True, max_length=256, return_tensors="pt")
            ids_t = enc["input_ids"].to(device)
            msk_t = enc["attention_mask"].to(device)
            lens_t = msk_t.sum(dim=1)

            torch.manual_seed(1000 * seed + ds_i)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(1000 * seed + ds_i)
            y_tr_np = y_all[fit_idx]
            y_mu = 0.0 if clf else float(y_tr_np.mean())
            y_sd = 1.0 if clf else max(float(y_tr_np.std()), 1e-12)
            y_tgt = torch.tensor(y_tr_np if clf else (y_tr_np - y_mu) / y_sd, dtype=torch.float32, device=device)
            loss_fn: nn.Module = nn.BCEWithLogitsLoss() if clf else nn.MSELoss()

            mdl = _Head().to(device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=1e-4, weight_decay=1e-2, fused=(device.type == "cuda"))
            tr_t = torch.tensor(fit_idx, dtype=torch.long, device=device)
            gen = torch.Generator(device=device).manual_seed(1000 * seed + ds_i)
            mdl.train()
            for _ in range(20):
                perm = torch.randperm(len(fit_idx), generator=gen, device=device)
                for s in range(0, len(fit_idx), 64):
                    b = perm[s : s + 64]
                    idx = tr_t[b]
                    max_l = max(int(lens_t[idx].max().item()), 2)
                    opt.zero_grad(set_to_none=True)
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out, _ = mdl(ids_t[idx, :max_l], msk_t[idx, :max_l])
                            loss = loss_fn(out.float(), y_tgt[b])
                    else:
                        out, _ = mdl(ids_t[idx, :max_l], msk_t[idx, :max_l])
                        loss = loss_fn(out, y_tgt[b])
                    loss.backward()
                    opt.step()

            mdl.eval()
            both_idx = np.concatenate([fit_idx, te_idx])
            ev_t = torch.tensor(both_idx, dtype=torch.long, device=device)
            p_parts, h_parts = [], []
            with torch.no_grad():
                for s in range(0, len(both_idx), 256):
                    idx = ev_t[s : s + 256]
                    max_l = max(int(lens_t[idx].max().item()), 2)
                    raw_out, h_b = mdl(ids_t[idx, :max_l], msk_t[idx, :max_l])
                    rd = raw_out.double()
                    p_parts.append((torch.sigmoid(rd) if clf else (rd * y_sd + y_mu)).cpu().numpy())
                    h_parts.append(h_b.float().cpu().numpy())
            p_both = np.concatenate(p_parts)
            h_both = np.concatenate(h_parts).astype(np.float64)
            p_fit = p_both[: len(fit_idx)]
            p_test = p_both[len(fit_idx) :]
            h_fit, h_test = h_both[: len(fit_idx)], h_both[len(fit_idx) :]

            x_std = preprocess_manual(load_features("all", ds, sp)[0], fit_mask).astype(np.float64)
            x_tr, x_te = x_std[fit_mask], x_std[te_mask]
            h_mu = h_fit.mean(axis=0, keepdims=True)
            h_sd = np.where(h_fit.std(axis=0, keepdims=True) > 1e-12, h_fit.std(axis=0, keepdims=True), 1.0)
            hx_tr = np.column_stack([(h_fit - h_mu) / h_sd, x_tr])
            hx_te = np.column_stack([(h_test - h_mu) / h_sd, x_te])

            p_fit_c = np.clip(p_fit, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if clf else p_fit
            p_te_c = np.clip(p_test, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if clf else p_test
            y_tr, y_te = y_all[fit_mask], y_all[te_mask]

            def clip_if_clf(v: np.ndarray) -> np.ndarray:
                return np.clip(v, PROBABILITY_CLIP_EPS, 1.0 - PROBABILITY_CLIP_EPS) if clf else v

            pred_feat = clip_if_clf(closed_form_ridge(x_tr, y_tr, x_te))
            pred_cat = clip_if_clf(closed_form_ridge(hx_tr, y_tr, hx_te))
            pred_gric = GRiC(task=task, preprocess=False).fit(x_tr, y_tr, p_fit_c).predict(x_te, p_te_c).astype(np.float64)
            pred_free = FreeSlopeGRiC(task=task, preprocess=False).fit(x_tr, y_tr, p_fit_c).predict(x_te, p_te_c).astype(np.float64)
            pred_clip = FreeSlopeGRiC(task=task, clip_gamma=(0.0, 1.0), preprocess=False).fit(x_tr, y_tr, p_fit_c).predict(x_te, p_te_c).astype(np.float64)
            pred_shrk = FreeSlopeGRiC(task=task, slope_penalty=30.0, preprocess=False).fit(x_tr, y_tr, p_fit_c).predict(x_te, p_te_c).astype(np.float64)
            pred_lgric = (
                LogitOffsetGRiC(alpha=3000.0, preprocess=False).fit(x_tr, y_tr, p_fit_c).predict(x_te, p_te_c).astype(np.float64)
                if clf
                else pred_gric
            )

            pred_eq = 0.5 * p_te_c + 0.5 * pred_feat
            pred_map = {
                "chemberta": p_te_c,
                "feature_only": pred_feat,
                "equal_avg": pred_eq,
                "concat": pred_cat,
                "gric_is": pred_gric,
                "free_gamma_is": pred_free,
                "clipped_gamma_is": pred_clip,
                "shrink_gamma_is": pred_shrk,
                "logit_or_gric_is": pred_lgric,
            }
            tcb_pred_dir = output_dir / "preds"
            tcb_pred_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                tcb_pred_dir / f"{ds}_seed{seed:03d}.npz",
                source=sp.loc[te_mask, "source"].to_numpy(dtype=str),
                source_row_id=sp.loc[te_mask, "source_row_id"].to_numpy(dtype=np.int64),
                drug=sp.loc[te_mask, "drug"].to_numpy(dtype=str),
                y_test=y_te,
                p_fit=p_fit,
                p_test=p_test,
                pred_concat_raw=pred_cat,
                **{f"pred__{k}": v for k, v in pred_map.items()},
            )

            for m_name, pv in pred_map.items():
                rows.append(
                    {
                        "dataset": ds,
                        "seed": seed,
                        "task": task,
                        "metric": metric,
                        "n_fit": int(len(fit_idx)),
                        "method": m_name,
                        "official": float(score_metric(y_te, pv, metric)),
                        **score_all(y_te, pv, task),
                    }
                )
    pd.DataFrame(rows).to_csv(output_dir / "tdc_chemberta_seeds.csv", index=False)


def run_temporal_chemberta_budgets(
    expansion_dir: Path,
    model_id: str,
    output_dir: Path,
    device_name: str,
) -> None:
    """Adapt frozen early-campaign ChemBERTa-77M-MTR across C in {32, 64, 128, full} unique molecules (Table S20)."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from gric import FreeSlopeGRiC, GRiC, closed_form_ridge

    device = torch.device(device_name)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = output_dir / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    base_cfg = AutoConfig.from_pretrained(model_id)
    base_model = AutoModel.from_pretrained(model_id)
    base_sd = {k: v.cpu().clone() for k, v in base_model.state_dict().items()}
    del base_model

    class _Reg(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = AutoModel.from_config(base_cfg)
            self.enc.load_state_dict(base_sd, strict=True)
            self.head = nn.Linear(base_cfg.hidden_size, 1)

        def forward(self, x_ids: torch.Tensor, x_msk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h_cls = self.enc(input_ids=x_ids, attention_mask=x_msk).last_hidden_state[:, 0, :]
            return self.head(h_cls).squeeze(-1), h_cls

    endpoints = {
        "logd": "LogD",
        "ksol": "KSOL",
        "hlm": "HLM CLint",
        "mlm": "MLM CLint",
        "caco_papp": "Caco-2 Permeability Papp A>B",
        "caco_efflux": "Caco-2 Permeability Efflux",
        "mppb": "MPPB",
        "mbpb": "MBPB",
        "mgmb": "MGMB",
    }
    weights = np.array([i / 20 for i in sorted(range(21), key=lambda i: (abs(i - 10), i))])
    plan = json.loads((expansion_dir / "plan.json").read_text())
    test_df = pd.read_csv(expansion_dir / "test_structures.csv")
    labels_df = pd.read_csv(expansion_dir / "source/expansion_data_test.csv")
    with np.load(expansion_dir / "features.npz", allow_pickle=False) as fz:
        feat_df = pd.DataFrame(fz["features"], index=fz["drugs"])

    _, cluster_all = np.unique(test_df["scaffold"].to_numpy(), return_inverse=True)
    n_groups = int(cluster_all.max() + 1)
    boot_weights = np.random.default_rng(1729).multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=2000)

    methods = [
        "chemberta",
        "mean_shift",
        "affine",
        "feature_only",
        "equal_avg",
        "weighted_avg",
        "gric",
        "free_gamma",
        "clipped_gamma",
        "shrink_gamma",
        "concat",
    ]
    m_idx = {m: i for i, m in enumerate(methods)}
    assay_rows: list[dict[str, object]] = []
    err_pools: dict[tuple[str, str], list[tuple[str, float, np.ndarray, np.ndarray]]] = {}

    for ep_i, (ep, col) in enumerate(endpoints.items()):
        earlier = pd.read_csv(expansion_dir / f"{ep}_earlier.csv")
        fit_idx = np.flatnonzero(earlier["role"] == "fit")
        val_idx = np.flatnonzero(earlier["role"] == "valid")
        adapt_idx = np.flatnonzero(earlier["role"] == "adaptation")
        y_earlier = earlier["y"].to_numpy(dtype=np.float64)
        scale_a = float(plan["endpoints"][ep]["scale"])

        drugs_all = [*earlier["drug"].tolist(), *test_df["drug"].tolist()]
        x_all = feat_df.loc[drugs_all].to_numpy(dtype=np.float64)
        x_adapt_all, x_test_all = x_all[adapt_idx], x_all[len(earlier) :]
        raw_t = pd.to_numeric(labels_df[col], errors="coerce").to_numpy(dtype=np.float64)
        y_test_full = raw_t if ep == "logd" else np.log10(1.0 + np.maximum(raw_t, 0.0))
        keep = np.isfinite(y_test_full) & test_df["novel"].to_numpy(dtype=bool)
        y_te_keep, cl_keep = y_test_full[keep], cluster_all[keep]

        cases = []
        for d_seed in (2001, 2002, 2003, 2004, 2005):
            perm = np.random.default_rng(d_seed).permutation(len(adapt_idx))
            for b_int in (32, 64, 128):
                if b_int < len(adapt_idx):
                    cases.append((str(b_int), perm[:b_int]))
        cases.append(("full", np.arange(len(adapt_idx))))

        enc = tok(drugs_all, padding=True, truncation=True, max_length=128, return_tensors="pt")
        ids_all, mask_all = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        seed_case_errs: dict[tuple[str, str], list[np.ndarray]] = {}

        for seed in (1, 2, 3, 4, 5):
            npz_p = pred_dir / f"{ep}_seed{seed:03d}.npz"
            if npz_p.exists():
                with np.load(npz_p, allow_pickle=False) as zp:
                    p_all, h_all = zp["p_all"].astype(np.float64), zp["h_all"].astype(np.float64)
            else:
                torch.manual_seed(1000 * seed + ep_i)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(1000 * seed + ep_i)
                y_fit, y_val = y_earlier[fit_idx], y_earlier[val_idx]
                mu, sd = float(y_fit.mean()), max(float(y_fit.std(ddof=0)), 1e-8)
                y_fit_t = torch.tensor((y_fit - mu) / sd, dtype=torch.float32, device=device)
                fit_t = torch.tensor(fit_idx, dtype=torch.long, device=device)
                val_t = torch.tensor(val_idx, dtype=torch.long, device=device)
                mdl = _Reg().to(device)
                opt = torch.optim.AdamW(mdl.parameters(), lr=1e-4, weight_decay=1e-2)
                gen = torch.Generator(device=device).manual_seed(1000 * seed + ep_i)
                best_mse, best_state = float("inf"), None
                for _ in range(25):
                    mdl.train()
                    perm_tr = torch.randperm(len(fit_idx), generator=gen, device=device)
                    for s in range(0, len(fit_idx), 64):
                        sl = perm_tr[s : s + 64]
                        idx = fit_t[sl]
                        opt.zero_grad(set_to_none=True)
                        if use_bf16:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                pr, _ = mdl(ids_all[idx], mask_all[idx])
                                loss = nn.functional.mse_loss(pr.float(), y_fit_t[sl])
                        else:
                            pr, _ = mdl(ids_all[idx], mask_all[idx])
                            loss = nn.functional.mse_loss(pr, y_fit_t[sl])
                        loss.backward()
                        opt.step()
                    mdl.eval()
                    vps = []
                    with torch.no_grad():
                        for s in range(0, len(val_idx), 256):
                            idx = val_t[s : s + 256]
                            vp, _ = mdl(ids_all[idx], mask_all[idx])
                            vps.append(vp.float().cpu().numpy())
                    vm = float(np.mean((np.concatenate(vps).astype(np.float64) * sd + mu - y_val) ** 2))
                    if vm < best_mse - 1e-12:
                        best_mse = vm
                        best_state = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                assert best_state is not None
                mdl.load_state_dict(best_state)
                mdl.eval()
                ps, hs = [], []
                all_t = torch.arange(ids_all.shape[0], dtype=torch.long, device=device)
                with torch.no_grad():
                    for s in range(0, ids_all.shape[0], 256):
                        idx = all_t[s : s + 256]
                        po, ho = mdl(ids_all[idx], mask_all[idx])
                        ps.append(po.float().cpu().numpy())
                        hs.append(ho.float().cpu().numpy())
                p_all = np.concatenate(ps).astype(np.float64) * sd + mu
                h_all = np.concatenate(hs).astype(np.float64)
                np.savez_compressed(npz_p, p_all=p_all, h_all=h_all)

            p_ad, p_te = p_all[adapt_idx], p_all[len(earlier) :][keep]
            h_ad, h_te = h_all[adapt_idx], h_all[len(earlier) :][keep]
            y_ad = y_earlier[adapt_idx]

            def clip_ep(v: np.ndarray) -> np.ndarray:
                return v if ep == "logd" else np.maximum(v, 0.0)

            for pol, a_fn in (("sum3000", lambda n: (3000.0, 30.0)), ("mean3", lambda n: (3.0 * n, 30.0 * n / 32.0))):
                for b_str, pos in cases:
                    a_val, sp_val = a_fn(len(pos))
                    n_c = len(pos)
                    raw_b = np.vstack([x_adapt_all[pos], x_test_all[keep]])
                    cm = np.zeros(len(raw_b), dtype=bool)
                    cm[:n_c] = True
                    xs = preprocess_manual(raw_b, cm).astype(np.float64)
                    xc, xt = xs[:n_c], xs[n_c:]
                    hm = h_ad[pos].mean(axis=0, keepdims=True)
                    hsd = np.where(h_ad[pos].std(axis=0, keepdims=True) > 1e-12, h_ad[pos].std(axis=0, keepdims=True), 1.0)
                    hxc, hxt = np.column_stack([(h_ad[pos] - hm) / hsd, xc]), np.column_stack([(h_te - hm) / hsd, xt])
                    pc_d, yc_d = p_ad[pos], y_ad[pos]
                    pf = closed_form_ridge(xc, yc_d, xt, alpha=a_val)
                    cv_m = np.zeros(len(weights), dtype=np.float64)
                    for tr_f, va_f in KFold(n_splits=3, shuffle=True, random_state=9173).split(xc):
                        f_va = closed_form_ridge(xc[tr_f], yc_d[tr_f], xc[va_f], alpha=a_val * len(tr_f) / n_c)
                        mix_v = weights[:, None] * pc_d[va_f][None, :] + (1.0 - weights[:, None]) * f_va[None, :]
                        cv_m += np.sum(np.abs(clip_ep(mix_v) - yc_d[va_f][None, :]), axis=1)
                    wb = float(weights[int(np.argmin(cv_m))])
                    p_cen, y_cen = pc_d - pc_d.mean(), yc_d - yc_d.mean()
                    b_af = float(np.dot(p_cen, y_cen) / np.dot(p_cen, p_cen)) if np.dot(p_cen, p_cen) > 1e-12 else 0.0
                    a_af = float(yc_d.mean() - b_af * pc_d.mean())
                    pr_map = {
                        "chemberta": clip_ep(p_te),
                        "mean_shift": clip_ep(p_te + float(np.mean(yc_d - pc_d))),
                        "affine": clip_ep(a_af + b_af * p_te),
                        "feature_only": clip_ep(pf),
                        "equal_avg": clip_ep(0.5 * p_te + 0.5 * pf),
                        "weighted_avg": clip_ep(wb * p_te + (1.0 - wb) * pf),
                        "gric": clip_ep(GRiC(alpha=a_val, task="regression", preprocess=False).fit(xc, yc_d, pc_d).predict(xt, p_te)),
                        "free_gamma": clip_ep(FreeSlopeGRiC(alpha=a_val, task="regression", preprocess=False).fit(xc, yc_d, pc_d).predict(xt, p_te)),
                        "clipped_gamma": clip_ep(FreeSlopeGRiC(alpha=a_val, task="regression", clip_gamma=(0.0, 1.0), preprocess=False).fit(xc, yc_d, pc_d).predict(xt, p_te)),
                        "shrink_gamma": clip_ep(FreeSlopeGRiC(alpha=a_val, task="regression", slope_penalty=sp_val, preprocess=False).fit(xc, yc_d, pc_d).predict(xt, p_te)),
                        "concat": clip_ep(closed_form_ridge(hxc, yc_d, hxt, alpha=a_val)),
                    }
                    seed_case_errs.setdefault((pol, b_str), []).append(
                        np.stack([np.abs(pr_map[m] - y_te_keep) for m in methods], axis=0)
                    )

        for (pol, b_str), e_lst in seed_case_errs.items():
            me = np.mean(np.stack(e_lst, axis=0), axis=0)
            mv = me.mean(axis=1)
            rec_a: dict[str, object] = {"policy": pol, "budget": b_str, "endpoint": ep, "assay": endpoints[ep], "n_test": int(keep.sum()), "scale": scale_a}
            for m in methods:
                rec_a[f"mae_{m}"] = float(mv[m_idx[m]])
            assay_rows.append(rec_a)
            err_pools.setdefault((pol, b_str), []).append((ep, scale_a, me, cl_keep))

    pd.DataFrame(assay_rows).to_csv(output_dir / "temporal_chemberta_assays.csv", index=False)
    macro_rows = []
    for (pol, b_str), items in sorted(err_pools.items()):
        pt_arr = np.stack([me.mean(axis=1) for _, _, me, _ in items], axis=0)
        bt_list = []
        for _, _, me, ck in items:
            cg = np.bincount(ck, minlength=n_groups).astype(np.float64)
            sg = np.stack([np.bincount(ck, weights=me[mi], minlength=n_groups) for mi in range(len(methods))], axis=0)
            bt_list.append((boot_weights @ sg.T) / (boot_weights @ cg)[:, None])
        bt_arr = np.stack(bt_list, axis=0)
        for c_name, ml, mr in (
            ("gric_vs_chemberta", "gric", "chemberta"),
            ("gric_vs_feature", "gric", "feature_only"),
            ("gric_vs_equal_avg", "gric", "equal_avg"),
            ("gric_vs_weighted_avg", "gric", "weighted_avg"),
            ("gric_vs_free_gamma", "gric", "free_gamma"),
            ("gric_vs_shrink_gamma", "gric", "shrink_gamma"),
            ("shrink_vs_free_gamma", "shrink_gamma", "free_gamma"),
        ):
            il, ir = m_idx[ml], m_idx[mr]
            rel_pt = 100.0 * (pt_arr[:, ir] - pt_arr[:, il]) / pt_arr[:, ir]
            rel_bt = np.mean(100.0 * (bt_arr[:, :, ir] - bt_arr[:, :, il]) / bt_arr[:, :, ir], axis=0)
            lo, hi = np.quantile(rel_bt, [0.025, 0.975])
            macro_rows.append(
                {
                    "policy": pol,
                    "budget": b_str,
                    "contrast": c_name,
                    "wins": int((pt_arr[:, il] < pt_arr[:, ir] - 1e-12).sum()),
                    "n_assays": len(items),
                    "rel_mae_red_mean_pct": float(np.mean(rel_pt)),
                    "rel_mae_red_med_pct": float(np.median(rel_pt)),
                    "rel_ci_lo": float(lo),
                    "rel_ci_hi": float(hi),
                }
            )
    pd.DataFrame(macro_rows).to_csv(output_dir / "temporal_chemberta_macro.csv", index=False)


def run_biogen_published_chemberta(
    raw_dir: Path,
    model_id: str,
    output_dir: Path,
    seeds: list[int],
    device_str: str,
) -> None:
    """Fine-tune ChemBERTa-77M-MTR on Biogen's exact published train--test splits matching GROVER (Table 9, Table S26)."""
    import random
    from transformers import AutoModel, AutoTokenizer
    from reproduce_fig8_oof_ablation_and_solver import BIOGEN_MPNN_SHA256, BIOGEN_MPNN_URL, GROVER_ASSAYS

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device = torch.device(device_str)
    output_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModel.from_pretrained(model_id)
    base_cfg = base_model.config
    base_sd = {k: v.cpu().clone() for k, v in base_model.state_dict().items()}
    del base_model

    class _CBReg(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = AutoModel.from_config(base_cfg)
            self.enc.load_state_dict(base_sd, strict=True)
            self.head = nn.Linear(base_cfg.hidden_size, 1)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
            return self.head(h).squeeze(-1), h

    rows: list[dict[str, object]] = []
    for a_idx, assay in enumerate(GROVER_ASSAYS):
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
        canons = np.array([canonical_smiles(s) or s for s in smiles], dtype=str)
        scaffolds = np.array(
            [MurckoScaffold.MurckoScaffoldSmiles(smiles=c, includeChirality=False) or c for c in canons],
            dtype=str,
        )
        y_all = frame["activity"].to_numpy(dtype=np.float64)
        n_train = len(tables[0])
        test = np.arange(n_train, len(y_all), dtype=np.int64)
        pub_tr = np.arange(n_train, dtype=np.int64)
        own_ov = np.isin(canons[test], canons[pub_tr])
        nov_scaf = ~np.isin(scaffolds[test], scaffolds[pub_tr])
        x_raw = build_feature_matrix(smiles)
        enc = tok(canons.tolist(), padding=True, truncation=True, max_length=128, return_tensors="pt")
        ids_t, mask_t = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        x_raw_t = torch.tensor(np.where(np.isfinite(x_raw), x_raw, np.nan), dtype=torch.float64, device=device)

        for seed in seeds:
            rows_ord = list(range(n_train))
            random.Random(seed).shuffle(rows_ord)
            tr_p, va_p, unused = np.split(np.asarray(rows_ord), [int(0.8 * n_train), int(0.9 * n_train)])
            readout_p = unused[~np.isin(canons[unused], canons[np.r_[tr_p, va_p]])]
            fit = np.union1d(tr_p, readout_p).astype(np.int64)
            valid = va_p[~np.isin(canons[va_p], canons[fit])].astype(np.int64)

            run_seed = 7000 * seed + 100 * a_idx
            torch.manual_seed(run_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(run_seed)
            y_mu, y_sd = float(y_all[fit].mean()), float(y_all[fit].std() + 1e-8)
            y_tr_t = torch.tensor((y_all[fit] - y_mu) / y_sd, dtype=torch.float32, device=device)
            fit_t = torch.tensor(fit, dtype=torch.long, device=device)
            val_t = torch.tensor(valid, dtype=torch.long, device=device)
            test_t = torch.tensor(test, dtype=torch.long, device=device)

            model = _CBReg().to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
            gen = torch.Generator(device=device)
            gen.manual_seed(run_seed)
            best_va, best_sd, ep20_sd = float("inf"), None, None
            use_amp = device.type == "cuda"
            for ep in range(1, 41):
                model.train()
                perm = torch.randperm(len(fit), generator=gen, device=device)
                for i in range(0, len(fit), 64):
                    idx = fit_t[perm[i : i + 64]]
                    yb = y_tr_t[perm[i : i + 64]]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        pred, _ = model(ids_t[idx], mask_t[idx])
                        loss = nn.functional.mse_loss(pred, yb)
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    pv = model(ids_t[val_t], mask_t[val_t])[0].float().cpu().numpy() * y_sd + y_mu
                va_mse = float(np.mean((y_all[valid] - pv) ** 2))
                if va_mse < best_va:
                    best_va = va_mse
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if ep == 20:
                    ep20_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            x_std = preprocess_tensor(x_raw_t, fit_t, device)
            x_tr, x_te = x_std[fit_t], x_std[test_t]
            y_tr_d = torch.tensor(y_all[fit], dtype=torch.float64, device=device)
            pf_te = ridge_dual_primal(x_tr, y_tr_d, x_te).cpu().numpy()

            for tag, sd_dict in (("ep20", ep20_sd), ("valbest", best_sd)):
                assert sd_dict is not None
                model.load_state_dict({k: v.to(device) for k, v in sd_dict.items()})
                model.eval()
                ev_idx = torch.cat([fit_t, test_t])
                ps, hs = [], []
                with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    for i in range(0, len(ev_idx), 256):
                        b_i = ev_idx[i : i + 256]
                        p_b, h_b = model(ids_t[b_i], mask_t[b_i])
                        ps.append(p_b.float().cpu().numpy())
                        hs.append(h_b.float().cpu().numpy())
                p_ev = np.concatenate(ps).astype(np.float64) * y_sd + y_mu
                h_ev = np.concatenate(hs).astype(np.float64)
                p_fit, p_te = p_ev[: len(fit)], p_ev[len(fit) :]
                h_fit, h_te = h_ev[: len(fit)], h_ev[len(fit) :]
                p_tr_t = torch.tensor(p_fit, dtype=torch.float64, device=device)
                p_te_t = torch.tensor(p_te, dtype=torch.float64, device=device)
                pred_fg_t, g_fg = free_gamma_ridge(x_tr, p_tr_t, y_tr_d, x_te, p_te_t)
                h_mu = h_fit.mean(axis=0, keepdims=True)
                h_sd = np.where(h_fit.std(axis=0, keepdims=True) > 1e-12, h_fit.std(axis=0, keepdims=True), 1.0)
                h_tr_t = torch.tensor((h_fit - h_mu) / h_sd, dtype=torch.float64, device=device)
                h_te_t = torch.tensor((h_te - h_mu) / h_sd, dtype=torch.float64, device=device)
                preds = {
                    "chemberta": p_te,
                    "feature_only": pf_te,
                    "equal_avg": 0.5 * p_te + 0.5 * pf_te,
                    "concat": ridge_dual_primal(torch.cat([h_tr_t, x_tr], dim=1), y_tr_d, torch.cat([h_te_t, x_te], dim=1)).cpu().numpy(),
                    "free_gamma_is": pred_fg_t.cpu().numpy(),
                    "gric_is": (p_te_t + ridge_dual_primal(x_tr, y_tr_d - p_tr_t, x_te)).cpu().numpy(),
                }
                for sub_name, msk in (("full", np.ones(len(test), dtype=bool)), ("no_dup", ~own_ov), ("novel_scaffold", nov_scaf)):
                    for m_name, yp in preds.items():
                        rows.append({
                            "protocol": tag, "assay": assay, "seed": seed, "subset": sub_name, "method": m_name,
                            "n_fit": len(fit), "n_test": int(msk.sum()),
                            "mae": float(np.mean(np.abs(y_all[test][msk] - yp[msk]))),
                            "g_free": g_fg,
                        })
    pd.DataFrame(rows).to_csv(output_dir / "biogen_published_chemberta.csv", index=False)


def parse_args() -> argparse.Namespace:
    """Parse CLI subcommands."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_reg = sub.add_parser("gcn-regression", help="Run 20-ep GCN + readouts on 11 Biogen/ASAP assays (Table 7).")
    p_reg.add_argument("--raw-dir", type=Path, default=DATA_ROOT / "external_regression")
    p_reg.add_argument("--graph-dir", type=Path, default=None)
    p_reg.add_argument("--output", type=Path, default=RESULTS_ROOT / "external_adme" / "gcn_regression.csv")
    p_reg.add_argument("--source", choices=("biogen", "asap", "all"), default="all")
    p_reg.add_argument("--assay", default=None)
    p_reg.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 6)))
    p_reg.add_argument("--device", default="cpu")

    p_mol = sub.add_parser("moleculenet-budgets", help="Run BACE/ClinTox/SIDER nested budget curves (Figure S3).")
    p_mol.add_argument("--raw-dir", type=Path, default=DATA_ROOT / "external_classification")
    p_mol.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "external_adme" / "moleculenet")
    p_mol.add_argument("--dataset", choices=(*MOLECULENET_SOURCES, "all"), default="all")
    p_mol.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 6)))
    p_mol.add_argument("--device", default="cpu")

    p_cb = sub.add_parser("chemberta", help="Fine-tune ChemBERTa-77M-MTR across 11 assays (Fig 7, Tables S14, S25).")
    p_cb.add_argument("--raw-dir", type=Path, default=DATA_ROOT / "external_regression")
    p_cb.add_argument("--b2-inputs", type=Path, default=None)
    p_cb.add_argument("--model-id", default=CHEMBERTA_MODEL_ID)
    p_cb.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "external_adme" / "chemberta")
    p_cb.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 6)))
    p_cb.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    p_tcb = sub.add_parser("tdc-chemberta", help="Fine-tune ChemBERTa-77M-MTR across 22 TDC endpoints (Tables 8, S19).")
    p_tcb.add_argument("--datasets", default="all")
    p_tcb.add_argument("--seeds", default="1:6")
    p_tcb.add_argument("--model-id", default=CHEMBERTA_MODEL_ID)
    p_tcb.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "tdc_chemberta")
    p_tcb.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    p_tmp = sub.add_parser(
        "temporal-chemberta",
        help="Adapt early-campaign ChemBERTa-77M-MTR across scarce unique-molecule budgets on ExpansionRx (Table S20).",
    )
    p_tmp.add_argument("--expansion-dir", type=Path, default=RESULTS_ROOT / "revision_expansionrx")
    p_tmp.add_argument("--model-id", default=CHEMBERTA_MODEL_ID)
    p_tmp.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "temporal_chemberta")
    p_tmp.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    p_bpub = sub.add_parser(
        "biogen-published-chemberta",
        help="Fine-tune ChemBERTa-77M-MTR on Biogen's published splits matching GROVER (Table 9, Table S26).",
    )
    p_bpub.add_argument("--raw-dir", type=Path, default=DATA_ROOT / "biogen_mpnn")
    p_bpub.add_argument("--model-id", default=CHEMBERTA_MODEL_ID)
    p_bpub.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "biogen_published_chemberta")
    p_bpub.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 6)))
    p_bpub.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    return parser.parse_args()


def main() -> int:
    """Dispatch external ADME(T) and ChemBERTa subcommands."""
    args = parse_args()
    if args.command == "gcn-regression":
        srcs = ("biogen", "asap") if args.source == "all" else (args.source,)
        run_external_gcn_regression(
            args.raw_dir,
            args.graph_dir,
            srcs,
            args.assay,
            args.seeds,
            args.device,
            args.output,
        )
    elif args.command == "moleculenet-budgets":
        ds_list = list(MOLECULENET_SOURCES) if args.dataset == "all" else [args.dataset]
        run_moleculenet_budgets(args.raw_dir, args.output_dir, ds_list, args.seeds, args.device)
    elif args.command == "chemberta":
        run_chemberta_benchmark(
            args.raw_dir,
            args.b2_inputs,
            args.model_id,
            args.output_dir,
            args.seeds,
            args.device,
        )
    elif args.command == "tdc-chemberta":
        from recap.data.datasets import parse_datasets, parse_seeds

        run_tdc_chemberta_benchmark(
            parse_datasets(args.datasets),
            parse_seeds(args.seeds),
            args.model_id,
            args.output_dir,
            args.device,
        )
    elif args.command == "temporal-chemberta":
        run_temporal_chemberta_budgets(
            args.expansion_dir,
            args.model_id,
            args.output_dir,
            args.device,
        )
    elif args.command == "biogen-published-chemberta":
        run_biogen_published_chemberta(
            args.raw_dir,
            args.model_id,
            args.output_dir,
            args.seeds,
            args.device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
