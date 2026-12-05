# GRiC: Post-Hoc Residual Correction of Frozen Molecular Predictors and Its Operating Regimes in ADMET Prediction

[![Release series DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21169165.svg)](https://doi.org/10.5281/zenodo.21169165)
[![MIT license](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**GRiC** (**G**raph neural network **R**es**i**dual **C**orrection) adapts a frozen scalar molecular predictor by treating its prediction $p$ as a unit-weight prior mean ($\gamma = 1$) and fitting closed-form ridge regression ($\lambda = 3000$) over 2,738 standardized RDKit descriptors to in-sample residuals $r_i^{\mathrm{IS}} = y_i - p_i$. By the Frisch–Waugh–Lovell (FWL) identity,

$$\hat{y}_{\mathrm{GRiC}} = p + R_\lambda(\mathbf{y} - \mathbf{p}) \equiv R_\lambda(\mathbf{y}) + \bigl(p - R_\lambda(\mathbf{p})\bigr),$$

GRiC requires neither upstream retraining, internal hidden embeddings, nor per-endpoint hyperparameter tuning (~30.5 ms per cached endpoint on a single CPU thread).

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

To run the full molecular featurization, GNN, ADMET-AI, and ChemBERTa benchmark suite:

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
├── scripts/            # 1:1 Table- and Figure-mapped benchmark & ablation CLI scripts (see scripts/README.md)
├── reproduce/          # CPU-only replay runner from frozen SHA-256-sealed prediction bundles (reproduce/README.md)
├── tests/              # Unit, numerical equivalence, and CLI integration tests
├── environment.yml     # Pinned benchmark Conda environment
└── pyproject.toml      # Package metadata and build configuration
```

Data, GNN caches, and generated results default to local `data/`, `cache/`, and `results/` directories (configurable via `RECAP_DATA_ROOT`, `RECAP_CACHE_ROOT`, and `RECAP_RESULTS_ROOT`).

---

## Reproducing Manuscript Tables and Figures

- **Fast CPU replay from frozen prediction archives (~270 MB, covering `tdc`, `external`, `grover`, `expansionrx`, and `chemberta`):** See [`reproduce/README.md`](reproduce/README.md) (`python reproduce/run.py score all --input /path/to/frozen-inputs --output results/replayed`).
- **Full end-to-end training & experiment scripts mapped to every Table and Figure:** See [`scripts/README.md`](scripts/README.md).

### Minimal Single-Endpoint Example (TDC DILI, Seed 1 on CPU)

```bash
python scripts/prepare_tdc_data.py --datasets dili --seeds 1
python scripts/train_gnn_cache.py --datasets dili --seeds 1 --device cpu
python scripts/reproduce_tab2_primary_benchmark.py score-gric --datasets dili --seeds 1
python scripts/reproduce_tab2_primary_benchmark.py consolidate primary_is
```

---

## Citation & License

- **Zenodo Concept DOI (latest release):** [`10.5281/zenodo.21169165`](https://doi.org/10.5281/zenodo.21169165) (initial `v1.0.1` archive: [`10.5281/zenodo.21237014`](https://doi.org/10.5281/zenodo.21237014))
- **License:** [MIT License](LICENSE)
