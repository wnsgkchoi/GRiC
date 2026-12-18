# GRiC

Graph neural network residual correction with molecular features for ADMET prediction without per-endpoint tuning

GRiC retains one prediction per compound from a frozen model and fits descriptor ridge regression to its training errors. The default penalty is 3000 for a sum of squared errors. The descriptor coefficients are fitted separately for each assay.

## Check the supplied results

From the extracted directory, run `python check_results.py` with Python 3.11. This uses only the standard library and the supplied CSV files. It checks the shared penalty, assay counts in the validation experiment, the two terms in Table 3, the split-level criterion in Figure 4 and the Biogen comparisons in Table S25. The checks use aggregate results and do not retrain a model.

## Install and test

The numerical experiments used Linux and Python 3.11.6. For the standalone correction model use `python -m pip install -e .`. For the study scripts and tests use the full environment.

```bash
conda env create -f environment.yml
conda activate recap
python -m pip install --no-deps -e .
python -m pytest -q tests
```

For a regression assay, let `X_fit` and `X_test` contain molecular features in the same column order. Use training labels `y_fit` and predictions `p_fit` and `p_test` from the same frozen predictor.

```python
from gric import GRiC

correction = GRiC(task="regression").fit(X_fit, y_fit, p_fit)
prediction = correction.predict(X_test, p_test)
```

## Locate an analysis

| Material | Files | What can be checked |
|---|---|---|
| Method, Table 1, Figures 1–2 | `src/gric/`, `src/recap/`, `figures/` | Correction and comparator implementations, inputs and fitting rules |
| Tables 2–3, Figure 3 | `results/validation/` | Seed-0 penalty choice, eight-penalty grid, validation draws, paired intervals and assay counts |
| Tables 4–5 and S3 | `results/tdc/`, [experiment commands](scripts/README.md) | Paired TDC comparisons and code for the refit and backbone studies |
| Table 6 and Tables S16–S20, S25 | `results/external/`, `results/chemberta/`, `results/expansionrx/`, `results/grover/` | External summaries, TDC ChemBERTa intervals and GROVER timings |
| Tables 7–9 | [experiment commands](scripts/README.md), `results/leaderboard_2026-07-02.csv` | Ablations, cross-fitting and the dated comparison scores |
| Figures 4–6 | `figures/data/` | Split-level alignment, paired MSE, sample size, label budgets and time |
| Additional file 2 | `scripts/prepare_tdc_data.py` | Frequencies and outcome distributions over seeds 1–5 |

`results/` holds selected numerical outputs. Some tables pool several experiments or give the protocol itself. See [study commands and coverage](scripts/README.md) and [prediction replay](reproduce/README.md) for inputs, prerequisites and limits. Original structures, model checkpoints, trained GNN caches and the optional frozen prediction bundles are excluded. The older public release and this revision differ. Use this package for the revised paper.

## Figures

Run `python figures/figure1.py` through `python figures/figure6.py` individually. Each writes the corresponding PDF under `figures/` using the included input files. Figure 1 was checked with RDKit 2022.09.5 and Matplotlib 3.10.8. Figures 2–6 were also checked in a separate plotting environment with Python 3.13, Matplotlib 3.10.9, NumPy 2.4.3, pandas 3.0.3 and SciPy 1.17.1. Font versions can affect the layout. The supplementary figures are supplied in Additional file 1.

## Data and licensing

TDC data are accessed through PyTDC. The external data loaders use [Biogen ADME](https://github.com/molecularinformatics/Computational-ADME), [ASAP–Polaris–OpenADMET](https://doi.org/10.5281/zenodo.15582067) and OpenADMET–ExpansionRx as specified in Methods S2. The ChemBERTa experiments use [DeepChem/ChemBERTa-77M-MTR](https://huggingface.co/DeepChem/ChemBERTa-77M-MTR). Access to these repositories and upstream FH-GNN and MLFGNN implementations is needed for the corresponding training commands. The MIT license applies to the GRiC code. Third-party datasets, weights and implementations retain their own terms.
