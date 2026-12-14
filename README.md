# GRiC: Graph Neural Network Residual Correction with Molecular Features for ADMET Prediction Without Per-Endpoint Validation Tuning

[![Release series DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21169165.svg)](https://doi.org/10.5281/zenodo.21169165)
[![MIT license](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**GRiC** (**G**raph neural network **R**es**i**dual **C**orrection) freezes any trained upstream predictor $s$ at unit weight ($\alpha = \beta = 1$) and fits closed-form ridge regression ($\lambda_0 = 3000$) over up to 2,738 standardized RDKit descriptors to direct in-sample residuals $r_i = y_i - s_i$. By the exact Frisch–Waugh–Lovell identity (at ridge residualizer $S_\lambda$),

$$\tilde{y}_{\mathrm{GRiC}} = s + R_{\lambda_0}(\mathbf{y} - \mathbf{s})(\mathbf{m}) \equiv R_{\lambda_0}(\mathbf{y})(\mathbf{m}) + \bigl(s - R_{\lambda_0}(\mathbf{s})(\mathbf{m})\bigr),$$

GRiC requires neither upstream retraining, internal hidden embeddings $\mathbf{h}$, nor per-endpoint validation tuning (`67.3 ms` median double-precision Cholesky solve across all 22 TDC endpoints on CPU after featurization). Empirical evaluations span **42 unique ADMET assays** (22 TDC endpoints, 6 Biogen ADME assays, 5 temporal ASAP–Polaris–OpenADMET assays, and 9 blind temporal OpenADMET-ExpansionRx assays), dual TDC graph backbones (lightweight 20-epoch Kipf–Welling GCN and internal 90/10 early-stopped Canonical GCN), 9 additional cached GNN architectures, pretrained GROVER-100M, fine-tuned ChemBERTa-77M-MTR, and Official FH-GNN / Official MLFGNN 80% Train+Valid refits.

---

## Installation

Install the lightweight core corrector package (`numpy`, `scipy`, `scikit-learn` — `import gric` requires neither RDKit nor PyTorch):

```bash
python3.11 -m pip install -e .
```

To include RDKit descriptor extraction (`compute_molecular_features`):

```bash
python3.11 -m pip install -e ".[chem]"
```

To run the full molecular featurization, GNN, LightGBM/CatBoost, and ChemBERTa benchmark suite:

```bash
conda env create -f environment.yml
conda activate recap
python -m pip install --no-deps -e .
python -m pytest -q tests
```

---

## Quickstart (`gric` Python Library)

```python
from gric import (
    FreeSlopeGRiC,
    GRiC,
    LogitOffsetGRiC,
    compute_molecular_features,
    fwl_decomposition,
)

# 1. Extract the 2,738-column five-family RDKit descriptor bank (ECFP4, MACCS, Avalon, ErG, RDKit 2D)
X_fit = compute_molecular_features(smiles_fit)
X_test = compute_molecular_features(smiles_test)

# 2. Unit-weight closed-form ridge residual correction (default alpha=3000.0)
corrector = GRiC(task="regression").fit(X_fit, y_fit, p_fit)
y_pred = corrector.predict(X_test, p_test)

# 3. Joint slope + descriptor ridge (Free-gamma, clipped [0, 1], or Shrink-gamma toward 1)
free_corrector = FreeSlopeGRiC(task="regression", clip_gamma=(0.0, 1.0)).fit(X_fit, y_fit, p_fit)
shrink_corrector = FreeSlopeGRiC(task="regression", slope_penalty=30.0).fit(X_fit, y_fit, p_fit)
y_pred_free = free_corrector.predict(X_test, p_test)

# 4. Calibrated binary probabilities without boundary clipping (L2-penalized BCE logit offset)
logit_corrector = LogitOffsetGRiC(alpha=3000.0).fit(X_fit_bin, y_fit_bin, prob_fit)
prob_pred = logit_corrector.predict_proba(X_test_bin, prob_test)
```

For backward compatibility with initial release `v1.0.1`, `from recap.correction import GRiC` remains supported alongside `from gric import GRiC`.

---

## Repository Structure

```text
GRiC/
├── src/
│   ├── gric/           # Primary public library (GRiC, FreeSlopeGRiC, LogitOffsetGRiC, FWL, RDKit features)
│   └── recap/          # Core data loaders, PyTorch Geometric GNN encoders, and v1.0.1 compatibility layer
├── scripts/            # Numerical experiment-reproduction CLI scripts outputting CSV/NPZ results (see scripts/README.md)
├── reproduce/          # CPU-only replay runner from frozen SHA-256-sealed prediction bundles (reproduce/README.md)
├── tests/              # Unit, numerical equivalence, and CLI integration tests
├── environment.yml     # Pinned benchmark Conda environment
└── pyproject.toml      # Package metadata and build configuration
```

Data, GNN caches, and generated results default to local `data/`, `cache/`, and `results/` directories (configurable via `RECAP_DATA_ROOT`, `RECAP_CACHE_ROOT`, and `RECAP_RESULTS_ROOT`).

---

## Reproducing Manuscript Tables and Figures

- **Fast CPU replay from frozen prediction archives (~270 MB, covering `tdc`, `external`, `grover`, `expansionrx`, and `chemberta`):** See [`reproduce/README.md`](reproduce/README.md) (`python reproduce/run.py score all --input /path/to/frozen-inputs --output results/replayed`).
- **Full end-to-end training & experiment scripts producing numerical results for every manuscript analysis:** See [`scripts/README.md`](scripts/README.md).

### Single-Endpoint CLI Quickstart (TDC DILI, Seed 1)

```bash
python scripts/prepare_tdc_data.py --datasets dili --seeds 1
python scripts/train_gnn_cache.py --datasets dili --seeds 1 --device cpu
python scripts/reproduce_tab2_primary_benchmark.py score-gric --datasets dili --seeds 1
python scripts/reproduce_tab2_primary_benchmark.py consolidate primary_is
```

*Note*: The `scripts/` directory contains purely result-reproducing CLI runners (CSV/NPZ outputs, without figure-plotting or LaTeX-table generators). Several modules retain initial `v1.0.1` script filenames for API/CI compatibility; see [`scripts/README.md`](scripts/README.md) for the exact mapping to the revised manuscript (`Tables 1–7` and `Tables S1–S31`), including Canonical GCN, Official FH-GNN / Official MLFGNN 22-endpoint refits, dual-GCN exact `7:1:2` 50-draw audits, pharmacokinetic $\ln(y)$ validation-selection checks, and Dual-GCN IS ablations.

---

## Citation & License

- **Zenodo Concept DOI (latest release):** [`10.5281/zenodo.21169165`](https://doi.org/10.5281/zenodo.21169165) (initial `v1.0.1` archive: [`10.5281/zenodo.21237014`](https://doi.org/10.5281/zenodo.21237014))
- **License:** [MIT License](LICENSE)
