# GRiC — Graph neural network residual correction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21169165.svg)](https://doi.org/10.5281/zenodo.21169165)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Naming.** The method is published as **GRiC** (Graph neural network residual correction),
> and the GitHub repository is named **GRiC**.
> The Python package under `src/` and the `recap` / `recap_valtuned` variant labels in the result
> tables retain the project's original internal codename. Read `recap` as GRiC throughout the code.

GRiC is a leakage-controlled graph neural network residual correction for ADMET molecular property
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
scripts/        run_* (compute experiments) | consolidate.py (raw shards -> results/tables/)
                | build_gnn_cache.py (deterministic GNN + backbone caches)
scripts/paper/  build_* (render the paper's tables and figures into paper/)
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

Each `run_*` script is shardable and resumable: existing shards are skipped, so a long run can be
interrupted and continued without recomputation.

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
python scripts/run_mechanism.py       --datasets all --seeds 1:6     # residual-target controls + instance-wise decomposition -> mechanism_controls.csv, instancewise_decomp.csv
python scripts/run_learncurve.py                                    # controlled subsampling learning curve (CPU) -> learncurve.csv
python scripts/run_selection_cost.py                                # selected-strength instability + effective df (CPU) -> selection_cost.csv

# 3) Consolidate the sharded raw runs into the committed results/tables/ CSVs
python scripts/consolidate.py trainval fusion_tv cotrain_dmpnn cotrain_gat cotrain_gin robustness

# 4) Render the paper tables and figures into paper/ (local; gitignored).
#    Paper builders live in scripts/paper/ and are named after each artifact's position in the paper.
python scripts/paper/build_architecture_figure.py   # Figure 1 (architecture)
python scripts/paper/build_regime_figure.py         # Figure 2 (training-size regime, spread-standardized advantage)
python scripts/paper/build_smalldata_figure.py      # Figure 3 (small-data: learning curve + selection cost)
python scripts/paper/build_decomp_figure.py         # Figure 4 (GNN-favorable-case recovery on DILI)
python scripts/paper/build_mechanism_figure.py      # Figure 5 (instance-wise correction magnitude vs GNN error)
python scripts/paper/build_hpo_figure.py            # Figure 6 (ridge-penalty insensitivity)
python scripts/paper/build_results_tables.py        # Table 2 (merged results: classification + regression)
python scripts/paper/build_addon_table.py           # Table 3 (post-hoc add-on to a tuned D-MPNN)
python scripts/paper/build_backbone_table.py        # Table 4 (correction across frozen backbones)
python scripts/paper/build_ablation_table.py        # Table 5 (design ablations: corrector family + correction space)
python scripts/paper/build_leaderboard_table.py     # Table 6 (TDC leaderboard comparison)
#    Table 1 (feature families) is static: paper/table1_features.tex.

# 5) Supplementary compute, then S-numbered figures/tables and assembly of supplement.tex
python scripts/run_k_sensitivity.py                     # K in {3,5,10} + test-time K-ensemble -> k_sensitivity.csv (GPU)
python scripts/run_corrector_probe.py                   # ridge vs untuned kernel-ridge corrector -> corrector_probe.csv (CPU)
python scripts/paper/build_reliability_figure.py        # Figure S1 (reliability diagrams)
python scripts/paper/build_epoch_sweep_figure.py        # Figures S2-S3 (GNN training-budget sweep)
python scripts/paper/build_decomp_supp_figure.py        # Figure S4 (recovery on the remaining endpoints)
python scripts/paper/build_vdss_lambda_figure.py        # Figure S5 (target heavy-tailedness vs optimal penalty)
python scripts/paper/build_interpret_figure.py          # Figure S6 (largest corrector weights)
python scripts/paper/build_ksensitivity_table.py        # Table S1 (cross-fitting K sensitivity)
python scripts/paper/build_corrector_table.py           # Table S2 (linear ridge vs kernel-ridge corrector)
python scripts/paper/build_mechanism_controls_table.py  # Table S3 (residual-target controls)
python scripts/paper/build_proxy_addon_table.py         # Table S4 (add-on across nine frozen backbones)
python scripts/paper/build_oof_table.py                 # Table S5 (out-of-fold vs in-sample residual)
python scripts/paper/build_gricvt_table.py              # Table S6 (validation-tuned GRiC_vt)
python scripts/paper/build_interpret_table.py           # Table S7 (inspectable corrector weights)
python scripts/paper/build_supplementary.py             # assembles supplement.tex
```

## Data and caches

The TDC ADMET benchmark group is downloaded automatically by the loaders and is also publicly
available at <https://tdcommons.ai>. The precomputed GNN embedding caches and molecular features
are regenerable from the code above.

## Citation

This repository is archived on Zenodo: [10.5281/zenodo.21169165](https://doi.org/10.5281/zenodo.21169165).
If you use this code, please cite the accompanying paper (citation to be added on publication).

## License

Released under the MIT License; see [LICENSE](LICENSE).
