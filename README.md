# GRiC

[![Original release DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21237014.svg)](https://doi.org/10.5281/zenodo.21237014)
[![MIT license](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

GRiC (Graph neural network Residual Correction) adds a molecular-feature correction to the prediction of a frozen GNN. The default is **in-sample**. For each endpoint, fit a ridge regression on the difference between the observed label and the frozen predictor's score on the same labeled molecules. At prediction time, add the estimated correction to the GNN score with coefficient one.

The benchmark uses ECFP, MACCS, Avalon, ErG and RDKit 2D descriptors. Their imputation medians, clipping bounds (1st and 99th percentiles) and scaling parameters are estimated on the fitting molecules. The ridge intercept is unpenalized and the sum-of-squares ridge penalty is 3,000. The common penalty and the benchmark GCN's 20-epoch budget were informed by earlier TDC validation experiments. The package name `recap` and some output column names retain the project's original name.

## Use an existing predictor

Install the corrector with Python 3.11 and `python -m pip install .` from the repository root. Supply raw numeric features with the same columns at fitting and prediction time. Each feature row, label and frozen score must refer to the same molecule.

```python
from recap.correction import GRiC

corrector = GRiC(task="classification")
corrector.fit(X_fit, y_fit, p_fit)
p_corrected = corrector.predict(X_new, p_new)
```

For binary classification, pass labels in {0, 1} and post-sigmoid probabilities. The corrected probability is clipped to [0.000001, 0.999999]. For regression, set `task="regression"` and supply scores on the label scale. Only molecular features and scalar predictions enter this API. The predictor can stay frozen throughout.

## Run the TDC ADMET benchmark

The full environment adds PyTorch, PyTorch Geometric, RDKit, PyTDC and the test dependencies. From the repository root run

```bash
conda env create -f environment.yml
conda activate recap
python -m pip install --no-deps -e .
python -m pytest -q tests
```

A complete CPU example for DILI and one seed follows.

```bash
python scripts/prepare_data.py --datasets dili --seeds 1
python scripts/build_gnn_cache.py --datasets dili --seeds 1 --device cpu
python scripts/run_primary.py --datasets dili --seeds 1
python scripts/consolidate.py primary_is
```

The first command obtains the original public TDC benchmark and checks its SHA-256. The second trains a single GCN on train plus validation. The last two fit GRiC, score the official test set and write `results/tables/primary_is.csv` and `primary_is_summary.csv`. Use `--datasets all --seeds 1:6` in the first three commands for the 22 endpoints and five seeds. Seed ranges exclude the upper bound. The cache builder also accepts devices such as `cuda:0`. [TDC ADMET benchmark](https://tdcommons.ai/benchmark/admet_group/)

## Experiment code

The package lives in `src/recap/`. The original benchmark drivers and the reported revision experiments are in `scripts/`. Revision scripts use the `Revision_` prefix. Data, checkpoints and generated outputs are local. You can change their locations with `RECAP_DATA_ROOT`, `RECAP_CACHE_ROOT` and `RECAP_RESULTS_ROOT`.

A new one-fit GCN and the historical GCN can differ at the same seed because the historical run consumed random numbers during fold training before fitting the final GCN. The experiment guide gives separate commands for a matched OOF control on a frozen GCN and for replaying that historical training order. [Experiment guide](scripts/README.md)

## Citation and license

The DOI badge identifies the original v1.0.1 archive. [Original release](https://doi.org/10.5281/zenodo.21237014) · [Release series](https://doi.org/10.5281/zenodo.21169165) · [MIT license](LICENSE)
