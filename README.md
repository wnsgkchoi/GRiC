# GRiC — Graph-neural-network Ridge Correction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20740271.svg)](https://doi.org/10.5281/zenodo.20740271)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Naming.** The method is published as **GRiC** (Graph-neural-network Ridge Correction of
> out-of-fold residuals on molecular descriptors). This repository, its Zenodo DOI, the `recap`
> Python package under `src/`, and the `recap` / `recap_valtuned` variant labels in the result tables
> keep the project's original codename, fixed once the DOI was minted. Read `recap` as GRiC
> throughout the code.

GRiC is a leakage-controlled additive residual correction for ADMET molecular property
prediction. A graph neural network — a deliberately weak, fixed GCN — is trained once, and a
ridge model fit to its out-of-fold residual supplies a manual-feature correction:

```
y_hat = f(G) + g(m)
```

where `f(G)` is the GNN prediction and `g(m)` is fit, from fingerprints and physicochemical
descriptors, to the part of the label the GNN missed. On all 22 endpoints of the Therapeutics
Data Commons (TDC) ADMET benchmark, GRiC is competitive with co-trained GNN+manual fusion
methods without co-training the encoder or tuning any hyperparameter, and its advantage is
concentrated on the small datasets typical of ADMET. Being deterministic, tuning-free, and
leakage-controlled, it also serves as a reproducible reference baseline.

This repository is a clean, deterministic reimplementation: GNN caches are built with fixed seeds,
deterministic algorithms, and fixed (seeded) cross-fitting partitions, so results are reproducible on
the same hardware/software stack; every committed table is regenerated from code.

## Repository layout

```
src/recap/
  data/         TDC loading, scaffold splits, loaders
  features/     manual blocks (ECFP, MACCS, Avalon, ErG, RDKit-2D) + assembly
  preprocess/   train-only impute / clip / standardize
  encoders/     deterministic GNN training + caching
  correction/   residual corrector (ridge / PLS) + additive application
  baselines/    concat / stacking / tuned linear readouts
  eval/         metrics (TDC-primary + full battery), calibration, bootstrap
  experiments/  trainval (GRiC + combiners), fusion (frozen-backbone fusion),
                cotrain (as-published end-to-end fusion), robustness (backbone sweep),
                valtuned (per-endpoint lambda/beta), primary (ablations)
  util/         progress / ETA reporting for sharded runs
scripts/        run_* (compute) | consolidate (-> tables) | analyze_* (summaries)
                | build_* (paper tables/figures) | status
results/tables/ committed, paper-ready CSVs (raw per-shard dirs are gitignored)
```

Large GNN caches (`cache/`) and the TDC data (`data/`) are gitignored and archived on Zenodo
(see below); rendered LaTeX tables and figures are written to a local `paper/` directory and
are not committed. The committed `results/tables/` is self-contained.

## Comparison protocol (fairness)

GRiC joins the line of work that helps a GNN with manual features. The reference, linear-fusion
and combiner baselines all share a single fixed GCN cache and the same manual-feature block, so
their differences isolate the combination operator rather than the encoder. Published fusion
methods (FH-GNN, Add-GNN, MLFGNN) are additionally run *as published*, co-trained end-to-end with
their own backbones (D-MPNN, GIN, GAT). All methods use the official TDC scaffold test set scored
once over five seeds; every tuned baseline and GRiC's validation-tuned variant select on the
TDC-primary metric only (auxiliary metrics are reported, never selected on); all 22 endpoints are
reported. Per-method reimplementation deviations are documented in [BASELINES.md](BASELINES.md).

## Installation

```bash
conda env create -f environment.yml && conda activate recap
```

`environment.yml` pins the dependencies; for GPU reproduction install the CUDA build of PyTorch
noted there. The package is importable from `src/` (see `pyproject.toml`).

## Reproduction

Each `run_*` script is shardable and resumable (existing shards are skipped); check progress at
any time with `scripts/status.py`.

```bash
# 1) Deterministic GNN caches: train-only (for epoch selection) + train+valid (TDC refit),
#    plus the backbone sweep used by the robustness analysis.
python scripts/build_gnn_cache.py --datasets all --seeds 1:6
python scripts/build_gnn_cache.py --datasets all --seeds 1:6 --fit-on trainval --cache-version gcn_tv
python scripts/build_gnn_cache.py --datasets all --seeds 0:5 --backbone gin   # repeat: gat, sage, dmpnn, ...

# 2) Compute (results written as resumable raw shards under results/<name>/)
python scripts/run_trainval.py        --datasets all --seeds 1:6   # GRiC + concat + combiners
python scripts/run_fusion_trainval.py --datasets all --seeds 1:6   # published fusion, frozen GCN
python scripts/run_cotrain.py --architecture dmpnn --heads fh,concat --datasets all --seeds 1:6 --out-name cotrain_dmpnn
python scripts/run_cotrain.py --architecture gin  --heads add        --datasets all --seeds 1:6 --out-name cotrain_gin
python scripts/run_cotrain.py --architecture gat  --heads mlf        --datasets all --seeds 1:6 --out-name cotrain_gat
python scripts/run_robustness.py      --datasets all --seeds 0:5     # backbone sweep
python scripts/run_ablations.py       --datasets all --seeds 1:6     # design-choice ablations

# 2b) Mechanism / interpretation analyses (write straight to results/tables/, no consolidate step)
python scripts/run_mechanism.py       --datasets all --seeds 1:6     # residual-target controls + rescue/retain -> mechanism_controls.csv, instancewise_decomp.csv
python scripts/run_learncurve.py                                    # controlled subsampling learning curve (CPU) -> learncurve.csv
python scripts/run_selection_cost.py                                # selected-strength instability + effective df (CPU) -> selection_cost.csv

# 3) Consolidate the sharded raw runs into the committed results/tables/ CSVs
python scripts/consolidate.py trainval fusion_tv cotrain_dmpnn cotrain_gat cotrain_gin robustness

# 4) Render the paper tables and figures into paper/ (local; gitignored).
#    Artifact files are named after their position in the paper: table{N}_*.tex, fig{N}_*.tex.
python scripts/build_architecture_figure.py  # Figure 1 (architecture)
python scripts/build_determinism_figure.py   # Figure 2 (run-to-run determinism: seed std by method)
python scripts/build_results_tables.py       # Table 2 (merged results: classification + regression, one table)
python scripts/build_regime_figure.py        # Figure 3 (training-size regime, spread-standardized advantage)
python scripts/build_smalldata_figure.py     # Figure 4 (small-data: learning curve + selection cost)
python scripts/build_mechanism_figure.py     # Figure 5 (instance-wise correction)
python scripts/build_decomp_figure.py        # Figure 6 (rescue/retain decomposition)
python scripts/build_backbone_table.py       # Table 3 (backbone)
python scripts/build_hpo_figure.py           # Figure 7 (lambda insensitivity)
python scripts/build_ablation_table.py       # Table 4 (ablations)
python scripts/build_leaderboard_table.py    # Table 5 (leaderboard)

# 5) Supplementary analyses and tables (S-numbered by order in the supplement)
python scripts/run_k_sensitivity.py          # K in {3,5,10} + test-time K-ensemble -> k_sensitivity.csv (GPU)
python scripts/run_corrector_probe.py        # ridge vs untuned kernel-ridge corrector -> corrector_probe.csv (CPU)
python scripts/build_reliability_figure.py   # Figure S1 (reliability diagrams)
python scripts/build_ksensitivity_table.py   # Table S5 (cross-fitting K sensitivity)
python scripts/build_corrector_table.py      # Table S6 (linear vs kernel-ridge corrector)
python scripts/build_mechanism_controls_table.py  # Table S7 (residual-target controls)
python scripts/build_supplementary.py        # Tables S1-S4 + assembles supplement.tex
```

Console summaries of each comparison are available via the `analyze_*` scripts
(`analyze_trainval`, `analyze_robustness`, `analyze_aspublished`, ...).

## Data and caches

The TDC ADMET benchmark group is downloaded automatically by the loaders and is also publicly
available at <https://tdcommons.ai>. The precomputed GNN embedding caches and molecular features
are regenerable from the code above.

## Citation

This repository is archived on Zenodo: [10.5281/zenodo.20740271](https://doi.org/10.5281/zenodo.20740271)
(concept DOI — always resolves to the latest version). If you use this code, please cite the
accompanying paper (citation to be added on publication).

## License

Released under the MIT License; see [LICENSE](LICENSE).
