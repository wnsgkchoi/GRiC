#!/usr/bin/env python3
"""Reproduce cross-assay surrogate adaptation of ADMET-AI v2 across 10 external ADME assays.

Manuscript coverage:
    - Main Table 5 & Graphical Abstract: TDC-overlap-filtered five-seed test MAE across
      5 ASAP OpenADMET (temporal-split) and 5 Biogen (scaffold-split) regression assays
      for zero-shot ADMET-AI v2 surrogates (ZS), scalar mean shift, affine recalibration,
      Feature-only ridge, unit-slope GRiC (gamma=1), Free-gamma, and the exploratory
      fitting-set gate (gamma_hat_free < 0.5).
    - Supplementary Table S12: Scarce unseen calibration budgets C in {16, 32, 64, 128}
      (10 SHA-256-seeded draws per split, within-draw descriptor preprocessing).

Prerequisites:
    - TDC raw tables (``python scripts/prepare_tdc_data.py --datasets dili --seeds 1``)
    - Official ``swansonk14/admet_ai`` tag ``v_2.0.0`` Chemprop v2 checkpoints and
      checksum-verified Biogen/ASAP CSVs are downloaded automatically on first run.

Example:
    python scripts/reproduce_tab5_admetai.py --device cuda:0 --output-dir results/admetai
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from _external_datasets import (
    REGRESSION_SOURCES,
    build_feature_matrix,
    canonical_smiles,
    fetch_verified_file,
    tdc_canonical_identities,
)
from gric import DEFAULT_RIDGE_ALPHA
from recap.paths import DATA_ROOT, RESULTS_ROOT

ADMETAI_V2_URL = (
    "https://raw.githubusercontent.com/swansonk14/admet_ai/v_2.0.0/"
    "admet_ai/resources/models/admet_regression"
)

SURROGATE_ASSAY_MAP: dict[tuple[str, str], tuple[str, str, str, object]] = {
    ("asap", "assay_02"): ("ASAP LogD", "Lipophilicity_AstraZeneca", "identity", lambda p, mw: p),
    ("asap", "assay_03"): ("ASAP MDR1-MDCKII", "Caco2_Wang", "+6 log10", lambda p, mw: p + 6.0),
    ("asap", "assay_00"): (
        "ASAP HLM",
        "Clearance_Microsome_AZ",
        "log10(CL)",
        lambda p, mw: np.log10(np.clip(p, 1.0, None)),
    ),
    ("asap", "assay_04"): (
        "ASAP MLM",
        "Clearance_Microsome_AZ",
        "log10(CL)",
        lambda p, mw: np.log10(np.clip(p, 1.0, None)),
    ),
    ("asap", "assay_01"): ("ASAP KSOL", "Solubility_AqSolDB", "+6 log10", lambda p, mw: p + 6.0),
    ("biogen", "assay_03"): (
        "Biogen Human PPB",
        "PPBR_AZ",
        "log10(100-p)",
        lambda p, mw: np.log10(np.clip(100.0 - p, 0.1, 100.0)),
    ),
    ("biogen", "assay_04"): (
        "Biogen Rat PPB",
        "PPBR_AZ",
        "log10(100-p)",
        lambda p, mw: np.log10(np.clip(100.0 - p, 0.1, 100.0)),
    ),
    ("biogen", "assay_00"): (
        "Biogen HLM",
        "Clearance_Microsome_AZ",
        "log10(CL)",
        lambda p, mw: np.log10(np.clip(p, 1.0, None)),
    ),
    ("biogen", "assay_05"): (
        "Biogen RLM",
        "Clearance_Microsome_AZ",
        "log10(CL)",
        lambda p, mw: np.log10(np.clip(p, 1.0, None)),
    ),
    ("biogen", "assay_02"): (
        "Biogen Solubility",
        "Solubility_AqSolDB",
        "+log10(MW)+3",
        lambda p, mw: p + np.log10(mw) + 3.0,
    ),
}


def preprocess_tensor(
    x_raw_t: torch.Tensor,
    fit_idx_t: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Fit median imputation, 1st/99th percentile clipping, and scaling on ``fit_idx_t``."""
    xf = x_raw_t[fit_idx_t]
    med = torch.nanmedian(xf, dim=0).values
    med = torch.where(torch.isfinite(med), med, torch.zeros_like(med))
    x = torch.where(torch.isfinite(x_raw_t), x_raw_t, med.unsqueeze(0))
    xf_imp = x[fit_idx_t]
    quantiles = torch.quantile(
        xf_imp, torch.tensor([0.01, 0.99], dtype=torch.float64, device=device), dim=0
    )
    x = torch.clamp(x, min=quantiles[0].unsqueeze(0), max=quantiles[1].unsqueeze(0))
    xf_clip = x[fit_idx_t]
    mu = xf_clip.mean(dim=0)
    sd = xf_clip.std(dim=0, unbiased=False)
    sd_safe = torch.where(sd > 1e-12, sd, torch.ones_like(sd))
    x_norm = (x - mu.unsqueeze(0)) / sd_safe.unsqueeze(0)
    return torch.where(sd.unsqueeze(0) > 1e-12, x_norm, torch.zeros_like(x_norm))


def ridge_dual_primal(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    alpha: float = DEFAULT_RIDGE_ALPHA,
) -> torch.Tensor:
    """Solve centered sum-loss ridge regression via dual or primal linear system."""
    n_samples, n_features = x_tr.shape
    xm = x_tr.mean(dim=0, keepdim=True)
    ym = y_tr.mean()
    xc = x_tr - xm
    yc = y_tr - ym
    xtec = x_te - xm
    if n_samples <= n_features:
        gram = xc @ xc.T
        gram.diagonal().add_(alpha)
        dual = torch.linalg.solve(gram, yc)
        return ym + xtec @ (xc.T @ dual)
    cov = xc.T @ xc
    cov.diagonal().add_(alpha)
    weights = torch.linalg.solve(cov, xc.T @ yc)
    return ym + xtec @ weights


def free_gamma_ridge(
    x_tr: torch.Tensor,
    p_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    p_te: torch.Tensor,
    alpha: float = DEFAULT_RIDGE_ALPHA,
) -> tuple[torch.Tensor, float]:
    """Solve semi-penalized joint ridge with unpenalized slope ``gamma`` on ``p``."""
    n_samples, n_features = x_tr.shape
    xm = x_tr.mean(dim=0, keepdim=True)
    pm = p_tr.mean()
    ym = y_tr.mean()
    xc = x_tr - xm
    pc = p_tr - pm
    yc = y_tr - ym
    if n_samples <= n_features:
        gram = xc @ xc.T
        gram.diagonal().add_(alpha)
        sy = alpha * torch.linalg.solve(gram, yc)
        sp = alpha * torch.linalg.solve(gram, pc)
    else:
        cov = xc.T @ xc
        cov.diagonal().add_(alpha)
        sy = yc - xc @ torch.linalg.solve(cov, xc.T @ yc)
        sp = pc - xc @ torch.linalg.solve(cov, xc.T @ pc)
    gamma = float((pc @ sy).item() / (float((pc @ sp).item()) + 1e-12))
    pred = gamma * p_te + ridge_dual_primal(x_tr, y_tr - gamma * p_tr, x_te, alpha)
    return pred, gamma


def fit_surrogate_readouts(
    x_tr: torch.Tensor,
    p_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    p_te: torch.Tensor,
) -> tuple[dict[str, np.ndarray], float]:
    """Evaluate ZS, Shift, Affine, Feature-only, GRiC, Free-gamma, Clipped, and Gate."""
    p_te_np = p_te.cpu().numpy()
    p_tr_np = p_tr.cpu().numpy()
    y_tr_np = y_tr.cpu().numpy()
    preds: dict[str, np.ndarray] = {"admetai_zs": p_te_np.copy()}
    preds["mean_shift"] = p_te_np + float(np.mean(y_tr_np - p_tr_np))
    p_var = float(np.var(p_tr_np))
    g_aff = float(np.cov(p_tr_np, y_tr_np, ddof=0)[0, 1] / (p_var + 1e-12))
    preds["affine"] = float(np.mean(y_tr_np)) + g_aff * (p_te_np - float(np.mean(p_tr_np)))
    preds["feature_only"] = ridge_dual_primal(x_tr, y_tr, x_te).cpu().numpy()
    preds["gric"] = (p_te + ridge_dual_primal(x_tr, y_tr - p_tr, x_te)).cpu().numpy()
    pred_fg_t, g_fg = free_gamma_ridge(x_tr, p_tr, y_tr, x_te, p_te)
    preds["free_gamma"] = pred_fg_t.cpu().numpy()
    g_clip = float(np.clip(g_fg, 0.0, 1.0))
    preds["clipped_gamma"] = (
        g_clip * p_te + ridge_dual_primal(x_tr, y_tr - g_clip * p_tr, x_te)
    ).cpu().numpy()
    preds["gate_gfree_lt05"] = preds["free_gamma"] if g_fg < 0.5 else preds["gric"]
    return preds, g_fg


def _normalize_chemprop_activation(obj: object) -> object:
    if isinstance(obj, dict):
        return {
            k: (
                v.__class__.__name__.lower()
                if isinstance(v, torch.nn.Module) and k == "activation"
                else _normalize_chemprop_activation(v)
            )
            for k, v in obj.items()
        }
    return obj


def score_admetai_ensemble(
    smiles_list: list[str],
    checkpoint_dir: Path | None,
    device: torch.device,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Run zero-shot inference with the official 5-model ADMET-AI v2.0.0 ensemble."""
    from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader
    from chemprop.models import MPNN

    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    mw = np.array([Descriptors.MolWt(m) if m is not None else np.nan for m in mols], dtype=np.float64)
    cache_dir = checkpoint_dir or (DATA_ROOT / "admet_ai_v2_checkpoints")
    cache_dir.mkdir(parents=True, exist_ok=True)

    models, cols = [], None
    for idx in range(5):
        raw_pt = cache_dir / f"model_{idx}.pt"
        compat_pt = cache_dir / f"model_{idx}_compat.pt"
        if not compat_pt.exists():
            if not raw_pt.exists():
                urlretrieve(f"{ADMETAI_V2_URL}/model_{idx}.pt", raw_pt)
            ckpt = torch.load(raw_pt, map_location="cpu", weights_only=False)
            ckpt["hyper_parameters"] = _normalize_chemprop_activation(ckpt["hyper_parameters"])
            torch.save(ckpt, compat_pt)
        ckpt = torch.load(compat_pt, map_location="cpu", weights_only=False)
        cols = ckpt.get("output_columns") or ckpt["hyper_parameters"].get("output_columns")
        model = MPNN.load_from_file(compat_pt, map_location=torch.device("cpu"))
        model.metrics = torch.nn.ModuleList()
        model = model.to(device)
        model.eval()
        models.append(model)

    dataset = MoleculeDataset([MoleculeDatapoint(mol=m) for m in mols])
    loader = build_dataloader(dataset, batch_size=256, shuffle=False, num_workers=0)
    ensemble_outputs = []
    with torch.no_grad():
        for model in models:
            chunks = []
            for batch in loader:
                batch.bmg.to(device)
                chunks.append(model(batch.bmg, None, None).cpu().numpy())
            ensemble_outputs.append(np.concatenate(chunks, axis=0))
    return pd.DataFrame(np.mean(ensemble_outputs, axis=0), columns=cols), mw


def build_public_external_entries(
    raw_dir: Path,
    seeds: list[int],
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
    """Load checksum-verified Biogen and ASAP tables, RDKit features, and split indices."""
    tdc_set = tdc_canonical_identities()
    entries: list[dict[str, object]] = []
    source_data: dict[str, dict[str, object]] = {}

    for source in ("biogen", "asap"):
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
        source_data[source] = {
            "canonical": keys.fillna("").to_numpy(),
            "tdc_overlap": overlap,
            "features": features,
            "labels": {},
        }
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
            aid = f"assay_{idx_a:02d}"
            y = table[assay].to_numpy(dtype=np.float64)
            usable = np.isfinite(y) & keys.notna().to_numpy()
            if source == "asap":
                test_frame = table[table["Set"] == "Test"]
                for item in exclusions.get(assay, []):
                    row_idx = test_frame.iloc[item["idx"]].name
                    usable[row_idx] = False
                if assay != "LogD":
                    y = np.log10(1.0 + np.maximum(y, 0.0))
            source_data[source]["labels"][aid] = y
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
                entries.append(
                    {
                        "source": source,
                        "assay_id": aid,
                        "seed": seed,
                        "dev_indices": fit,
                        "test_indices": test,
                    }
                )
    return entries, source_data


def cluster_bootstrap_mae_ci(
    canon_list: list[str],
    y_true: np.ndarray,
    pred_cand: np.ndarray,
    pred_ref: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute canonical-molecule cluster bootstrap 95% CI for MAE(ref) - MAE(cand)."""
    df = pd.DataFrame(
        {"c": canon_list, "ea": np.abs(y_true - pred_cand), "eb": np.abs(y_true - pred_ref)}
    )
    grouped = df.groupby("c", sort=False).agg(ea=("ea", "sum"), eb=("eb", "sum"), n=("ea", "size"))
    ea_c = grouped["ea"].to_numpy()
    eb_c = grouped["eb"].to_numpy()
    n_c = grouped["n"].to_numpy()
    point = float((eb_c.sum() - ea_c.sum()) / n_c.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n_c), size=(n_boot, len(n_c)))
    diffs = (eb_c[idx].sum(axis=1) - ea_c[idx].sum(axis=1)) / n_c[idx].sum(axis=1)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return point, float(lo), float(hi)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--raw-dir", type=Path, default=DATA_ROOT / "external_regression")
    parser.add_argument("--b2-inputs", type=Path, default=None, help="Optional cached b2_inputs dir.")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="ADMET-AI checkpoint cache dir.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_ROOT / "admetai")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 6)))
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> int:
    """Run TDC-overlap-filtered ADMET-AI v2 adaptation across full pools and unseen budgets."""
    args = parse_args()
    t0 = time.time()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.b2_inputs is not None:
        plan = json.loads((args.b2_inputs / "frozen_plan.json").read_text())["entries"]
        entries = [e for e in plan if int(e["seed"]) in args.seeds]
        source_data: dict[str, dict[str, object]] = {}
        for src in ("asap", "biogen"):
            idf = pd.read_csv(args.b2_inputs / f"{src}_identities.csv")
            with np.load(args.b2_inputs / f"{src}_features.npz", allow_pickle=False) as z:
                x_np = z["x"]
            labels = {
                f"assay_{i:02d}": np.load(args.b2_inputs / f"{src}_assay_{i:02d}_labels.npy").astype(
                    np.float64
                )
                for i in range(5 if src == "asap" else 6)
            }
            source_data[src] = {
                "canonical": idf["canonical"].to_numpy(),
                "tdc_overlap": idf["tdc_any_overlap"].to_numpy(dtype=bool),
                "features": x_np,
                "labels": labels,
            }
    else:
        entries, source_data = build_public_external_entries(args.raw_dir, args.seeds)

    preds_src, mw_src, x_raw_t = {}, {}, {}
    for src in ("asap", "biogen"):
        preds_src[src], mw_src[src] = score_admetai_ensemble(
            source_data[src]["canonical"].tolist(), args.checkpoint_dir, device
        )
        x_np = source_data[src]["features"]
        x_raw_t[src] = torch.tensor(
            np.where(np.isfinite(x_np), x_np, np.nan), dtype=torch.float64, device=device
        )

    full_rows, budget_rows = [], []
    pooled: dict[tuple[str, str, str, str, str], dict[str, object]] = {}

    for entry in entries:
        key = (str(entry["source"]), str(entry["assay_id"]))
        if key not in SURROGATE_ASSAY_MAP:
            continue
        src, aid = key
        label, task_col, tf_label, tf_fn = SURROGATE_ASSAY_MAP[key]
        seed = int(entry["seed"])
        fit_all = np.asarray(entry["dev_indices"], dtype=np.int64)
        test_all = np.asarray(entry["test_indices"], dtype=np.int64)
        y_all = source_data[src]["labels"][aid]
        p_all = tf_fn(preds_src[src][task_col].to_numpy(dtype=np.float64), mw_src[src])
        tdc_ov = source_data[src]["tdc_overlap"]
        canons = source_data[src]["canonical"]

        subsets = [
            ("tdc_overlap_filtered", fit_all[~tdc_ov[fit_all]], test_all[~tdc_ov[test_all]]),
            ("excl_test_tdc", fit_all, test_all[~tdc_ov[test_all]]),
        ]
        for sub_name, fit, test in subsets:
            fit_t = torch.tensor(fit, dtype=torch.long, device=device)
            test_t = torch.tensor(test, dtype=torch.long, device=device)
            x_std = preprocess_tensor(x_raw_t[src], fit_t, device)
            x_tr, x_te = x_std[fit_t], x_std[test_t]
            y_tr = torch.tensor(y_all[fit], dtype=torch.float64, device=device)
            p_tr = torch.tensor(p_all[fit], dtype=torch.float64, device=device)
            p_te = torch.tensor(p_all[test], dtype=torch.float64, device=device)
            yt = y_all[test]

            preds, g_fg = fit_surrogate_readouts(x_tr, p_tr, y_tr, x_te, p_te)
            rp_te = ridge_dual_primal(x_tr, p_tr, x_te).cpu().numpy()
            p_perp = p_all[test] - rp_te
            y_perp = yt - preds["feature_only"]
            gamma_star = float((p_perp @ y_perp) / (p_perp @ p_perp + 1e-12))
            orth_frac = float(np.var(p_perp) / (np.var(p_all[test]) + 1e-12))

            for m_name, yp in preds.items():
                full_rows.append(
                    {
                        "subset": sub_name,
                        "source": src,
                        "assay_id": aid,
                        "assay": label,
                        "admetai_task": task_col,
                        "transform": tf_label,
                        "seed": seed,
                        "n_fit": int(len(fit)),
                        "n_test": int(len(test)),
                        "method": m_name,
                        "mae": float(np.mean(np.abs(yt - yp))),
                        "rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
                        "spearman": float(spearmanr(yt, yp).statistic),
                        "g_free": g_fg,
                        "gamma_star": gamma_star,
                        "orth_var_frac": orth_frac,
                    }
                )

            if sub_name == "tdc_overlap_filtered":
                pk = (src, aid, label, task_col, tf_label)
                if pk not in pooled:
                    pooled[pk] = {"canon": [], "y": [], "preds": {m: [] for m in preds}}
                pooled[pk]["canon"].extend(canons[test].tolist())
                pooled[pk]["y"].append(yt)
                for m_name, yp in preds.items():
                    pooled[pk]["preds"][m_name].append(yp)

                aid_salt = int(hashlib.sha256(f"{src}:{aid}".encode()).hexdigest(), 16) % 97
                rng = np.random.default_rng(202600 + seed * 100 + aid_salt)
                for budget in (16, 32, 64, 128):
                    if len(fit) < budget:
                        continue
                    for draw in range(10):
                        sub_idx = rng.choice(fit, size=budget, replace=False)
                        sub_t = torch.tensor(sub_idx, dtype=torch.long, device=device)
                        xs = preprocess_tensor(x_raw_t[src], sub_t, device)
                        p_b, g_b = fit_surrogate_readouts(
                            xs[sub_t],
                            torch.tensor(p_all[sub_idx], dtype=torch.float64, device=device),
                            torch.tensor(y_all[sub_idx], dtype=torch.float64, device=device),
                            xs[test_t],
                            p_te,
                        )
                        for m_name, yp in p_b.items():
                            budget_rows.append(
                                {
                                    "source": src,
                                    "assay_id": aid,
                                    "assay": label,
                                    "seed": seed,
                                    "budget": budget,
                                    "draw": draw,
                                    "method": m_name,
                                    "mae": float(np.mean(np.abs(yt - yp))),
                                    "rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
                                    "spearman": float(spearmanr(yt, yp).statistic),
                                    "g_free": g_b,
                                }
                            )

    full_df = pd.DataFrame(full_rows)
    bud_df = pd.DataFrame(budget_rows)
    ci_rows = []
    for (src, aid, label, task_col, tf_label), d in sorted(pooled.items()):
        yt = np.concatenate(d["y"])
        p_gric = np.concatenate(d["preds"]["gric"])
        sub_full = full_df[(full_df["subset"] == "tdc_overlap_filtered") & (full_df["assay"] == label)]
        rec: dict[str, object] = {
            "source": src,
            "assay_id": aid,
            "assay": label,
            "admetai_task": task_col,
            "transform": tf_label,
            "n_fit": float(sub_full["n_fit"].mean()),
            "n_test": float(sub_full["n_test"].mean()),
            "g_free": float(sub_full[sub_full["method"] == "gric"]["g_free"].mean()),
            "gamma_star": float(sub_full[sub_full["method"] == "gric"]["gamma_star"].mean()),
            "orth_var_frac": float(sub_full[sub_full["method"] == "gric"]["orth_var_frac"].mean()),
        }
        for m_name in (
            "admetai_zs",
            "mean_shift",
            "affine",
            "feature_only",
            "gric",
            "free_gamma",
            "clipped_gamma",
            "gate_gfree_lt05",
        ):
            rec[f"mae_{m_name}"] = float(sub_full[sub_full["method"] == m_name]["mae"].mean())
            rec[f"rmse_{m_name}"] = float(sub_full[sub_full["method"] == m_name]["rmse"].mean())
            rec[f"rho_{m_name}"] = float(sub_full[sub_full["method"] == m_name]["spearman"].mean())
        for ref in ("admetai_zs", "mean_shift", "affine", "feature_only", "free_gamma"):
            pt, lo, hi = cluster_bootstrap_mae_ci(
                d["canon"], yt, p_gric, np.concatenate(d["preds"][ref])
            )
            rec[f"dmae_vs_{ref}"] = pt
            rec[f"ci_lo_vs_{ref}"] = lo
            rec[f"ci_hi_vs_{ref}"] = hi
        ci_rows.append(rec)

    full_df.to_csv(args.output_dir / "admetai_full.csv", index=False)
    bud_df.to_csv(args.output_dir / "admetai_budgets.csv", index=False)
    pd.DataFrame(ci_rows).to_csv(args.output_dir / "admetai_summary_ci.csv", index=False)
    print(f"Wrote ADMET-AI results to {args.output_dir} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
