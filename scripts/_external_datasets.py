"""Shared data downloaders, SHA-256 checks, and SMILES utilities for external ADME(T) sets.

Covers the checksum-verified public Biogen Computational-ADME repository,
ASAP-Polaris-OpenADMET v2 release, and DeepChem MoleculeNet classification tables.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.request import urlopen

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gric import DEFAULT_RIDGE_ALPHA
from recap.data.datasets import ADMET_DATASETS
from recap.features.blocks import FAMILIES, family_fn
from recap.paths import TDC_ROOT

if TYPE_CHECKING:
    import torch

REGRESSION_SOURCES: dict[str, tuple[str, str, str]] = {
    "biogen": (
        "biogen_3521.csv",
        "https://raw.githubusercontent.com/molecularinformatics/Computational-ADME/"
        "b00df003de117ce9e5b381afd886095c5f2af2d5/ADME_public_set_3521.csv",
        "2cfabc2667740c224487876c33b23124159ef43294e0f9e4d926cb6276c95a3b",
    ),
    "asap": (
        "asap_ADMET.csv",
        "https://zenodo.org/records/15582067/files/ADMET.csv?download=1",
        "3388480e9a312c17c9b621352f9414b0456ac19fc44604570e82a112e2200603",
    ),
    "exclusions": (
        "asap_exclusions.json",
        "https://raw.githubusercontent.com/asapdiscovery/asap-polaris-blind-challenge-examples/"
        "main/evaluation/data/exclusions/admet.json",
        "c2ac915f15877ff6f8389a8547e06b2a0762f228d2fec657acffc2fda5dc4b34",
    ),
}

MOLECULENET_BASE_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/"
MOLECULENET_SOURCES: dict[str, tuple[str, str, str, str]] = {
    "bace": (
        "bace.csv",
        "mol",
        "Class",
        "f3fb9ce90bada3e2bd6148b0df13f8f8145a357bf87df0dd5b391ede974fc737",
    ),
    "clintox": (
        "clintox.csv.gz",
        "smiles",
        "CT_TOX",
        "7324a84a180ad9068d3847677c85d3847677c85d58e8432e82b3ae6ac95cf0e98b3a58d9697"
        if False
        else "7324a84a180ad9068d3847677c85d58e8432e82b3ae6ac95cf0e98b3a58d9697",
    ),
    "sider": (
        "sider.csv.gz",
        "smiles",
        "Hepatobiliary disorders",
        "4cc7ccb20dded475853c583596e227116c222c6ca7dbb40159bdbe9ee3f099b9",
    ),
}


def fetch_verified_file(
    directory: Path,
    filename: str,
    url: str,
    expected_sha256: str,
) -> Path:
    """Fetch ``url`` into ``directory / filename`` if missing and verify its SHA-256."""
    path = Path(directory) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(url, timeout=90) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != expected_sha256:
            raise ValueError(f"SHA-256 mismatch when downloading {url}")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            out.write(content)
        Path(out.name).replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for cached file {path}")
    return path


def canonical_smiles(smiles: str) -> str | None:
    """Return canonical isomeric RDKit SMILES, or ``None`` if parsing fails."""
    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else None


def murcko_scaffold_id(smiles: str) -> str:
    """Return Bemis-Murcko scaffold SMILES, falling back to canonical SMILES if acyclic."""
    scaf = MurckoScaffold.MurckoScaffoldSmiles(smiles=str(smiles), includeChirality=False)
    return scaf or f"acyclic:{smiles}"


def tdc_canonical_identities() -> set[str]:
    """Collect exact canonical isomeric SMILES across all 22 local PyTDC 0.4.1 datasets."""
    raw_smiles: set[str] = set()
    for dataset in ADMET_DATASETS:
        for split_file in ("train_val.csv", "test.csv"):
            table = pd.read_csv(TDC_ROOT / "admet_group" / dataset / split_file)
            col = "Drug" if "Drug" in table.columns else "SMILES"
            raw_smiles.update(table[col].dropna().astype(str))
    return {canon for smi in raw_smiles if (canon := canonical_smiles(smi)) is not None}


def build_feature_matrix(smiles_list: list[str] | np.ndarray) -> np.ndarray:
    """Compute the 2,738-column five-family RDKit feature matrix for ``smiles_list``."""
    mols = [Chem.MolFromSmiles(str(s)) for s in smiles_list]
    blocks = [np.stack([family_fn(fam)(mol) for mol in mols]) for fam in FAMILIES]
    return np.column_stack(blocks).astype(np.float32)


def preprocess_tensor(
    x_raw_t: torch.Tensor,
    fit_idx_t: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Fit median imputation, 1st/99th percentile clipping, and scaling on ``fit_idx_t``."""
    import torch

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
    import torch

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
    import torch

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
    seed_ids: list[int] | np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Compute canonical-molecule cluster bootstrap 95% CI for MAE(ref) - MAE(cand).

    When ``seed_ids`` is supplied, canonical-molecule cluster draws are shared across
    seeds and per-seed MAE differences are averaged with equal weight per seed so the
    contrast matches equal-seed five-seed table means even when scaffold test sizes vary.
    """
    ea_all = np.abs(y_true - pred_cand)
    eb_all = np.abs(y_true - pred_ref)
    if seed_ids is None:
        df = pd.DataFrame({"c": canon_list, "ea": ea_all, "eb": eb_all})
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

    s_arr = np.asarray(seed_ids, dtype=np.int64)
    uniq_seeds = sorted(np.unique(s_arr).tolist())
    seen: dict[str, int] = {}
    for c_str in canon_list:
        if c_str not in seen:
            seen[c_str] = len(seen)
    m_clusters = len(seen)
    c_idx_all = np.array([seen[c_str] for c_str in canon_list], dtype=np.int64)
    d_all = eb_all - ea_all

    cnt_mat = np.zeros((len(uniq_seeds), m_clusters), dtype=np.float64)
    sum_mat = np.zeros((len(uniq_seeds), m_clusters), dtype=np.float64)
    seed_pts = []
    for k_s, sv in enumerate(uniq_seeds):
        msk = s_arr == sv
        seed_pts.append(float(d_all[msk].mean()))
        cnt_mat[k_s] = np.bincount(c_idx_all[msk], minlength=m_clusters)
        sum_mat[k_s] = np.bincount(c_idx_all[msk], weights=d_all[msk], minlength=m_clusters)

    point = float(np.mean(seed_pts))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, m_clusters, size=(n_boot, m_clusters))
    mult = np.apply_along_axis(lambda r: np.bincount(r, minlength=m_clusters), 1, draws).astype(np.float64)
    num = mult @ sum_mat.T
    den = np.maximum(mult @ cnt_mat.T, 1.0)
    diffs = (num / den).mean(axis=1)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return point, float(lo), float(hi)
