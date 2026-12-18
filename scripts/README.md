# Experiment guide

Run commands from the package root after [installation](../README.md). Use a writable results directory. Training the neural models requires the relevant data and a suitable device. The examples use CUDA. A seed range such as `1:6` runs seeds 1–5. The default directories are `data/`, `cache/` and `results/`. The corresponding overrides are `RECAP_DATA_ROOT`, `RECAP_CACHE_ROOT` and `RECAP_RESULTS_ROOT`. Set them before importing the package.

## Study index

| Entry point | Analysis |
|---|---|
| `backbones.py` | Fit and compare GNN backbones and FH-GNN residual corrections (Table 5, Tables S14 and S23). |
| `cross_fitting_and_solvers.py` | Compare cross-fitting, checkpoint and solver choices (Table 8, Tables S10 and S21–S22, Methods S2). |
| `expansionrx.py` | Run the temporal adaptation experiments with GCN and D-MPNN on ExpansionRx (Table 6 and Table S19). |
| `external_predictors.py` | Evaluate GCN and ChemBERTa on TDC and external data (Figure 5c, Table 6, Tables S16–S18, S20, S24–S25 and S38). |
| `matched_controls.py` | Fit fixed and tuned readouts, bootstrap matched comparisons and evaluate penalty selection (Tables S3 and S37, Methods S2). |
| `prepare_tdc_data.py` | Prepare TDC splits and molecular features, and summarize outcomes (Tables S1, S2 and S40 and Additional file 2). |
| `refit_benchmark.py` | Train and compare the refitted GCN and reconstructed fusion models (Table 4, Tables S29 and S37). |
| `reproduce_canonical_gcn.py` | Fit Canonical GCN and assess the effect of checkpoint choice and logit compression (Table 5, Figure S1 and Tables S27–S30). |
| `reproduce_is_ablations_and_hpo.py` | Compute ablations, tuning controls and ridge identities (Table 7 and Tables S4–S5, S15, S27 and S33–S34). |
| `reproduce_official_fusion_22.py` | Evaluate the published FH-GNN and MLFGNN implementations (Table 4, Table S29 and Figure S5). |
| `reproduce_val_selection_exact50.py` | Evaluate scaffold partitions, penalty sensitivity and outcome transformations (Figures S3–S4 and Tables S31, S42 and S43). |
| `reproduce_validation_selection.py` | Reproduce validation subsampling and selection of the shared penalty (Figure 3, Tables 2–3, S35–S36, S41 and S44). |
| `score_decomposition.py` | Compute residual signal, alignment and binary decision retention (Figure 4, Figure S2 and Table S6). |
| `target_scale_and_leaderboard.py` | Assess outcome transformations and clipping, and compare published scores (Table 9 and Tables S11, S13 and S40). |
| `targets_and_descriptors.py` | Compare residual targets and molecular feature sets (Table 7, Tables S7–S9 and S12). |
| `train_gnn_cache.py` | Train GNNs and store predictions for the training and refitting protocols in Methods S2. |

The two files starting with an underscore handle data loading and work allocation. Tables 1, S2, S26, S32 and S39 describe the model definitions, inputs, protocols and search grids. Figures S3–S4 summarize penalty selection and the repeated validation draws. Run `python reproduce/criteria.py` to recompute Tables S33, S46 and S47 from the eight assays in `results/validation/criterion_scores.csv`. The two score columns are the official test metric after selection by validation Brier loss or the official metric. The paired intervals resample assays 10,000 times using seed 2026. This package does not include a standalone reconstruction of the separate Biogen validation-reuse experiment in Table S45 or a GROVER trainer. The supplied GROVER results are from [prediction replay](../reproduce/README.md). Individual commands below are grouped by study. Some require upstream artifacts produced in another group.

## Commands

### 1. Data and upstream models

```bash
python scripts/prepare_tdc_data.py --datasets all --seeds 0:6
python scripts/prepare_tdc_data.py --datasets all --seeds 1:6 --write-distributions --distributions-out 'results/Additional file 2.csv'
python scripts/train_gnn_cache.py --fit-on train --cache-version gcn_archived --archived-training-order --device cuda:0
python scripts/train_gnn_cache.py --fit-on trainval --cache-version gcn_tv_archived --archived-training-order --device cuda:0

# Canonical 77-d GCN (val_es, internal 90/10 clean_es, and epoch snapshots 20..100) across seeds 0..4:
python scripts/reproduce_canonical_gcn.py train --datasets all --device cuda:0
python scripts/reproduce_canonical_gcn.py analyze
python scripts/reproduce_canonical_gcn.py alpha-sensitivity --datasets all --device cuda:0
```

### 2. Shared penalty and validation sample size (Figure 3, Tables 2–3, S4, S35–S36, S41 and S44)

```bash
python scripts/train_gnn_cache.py --fit-on train --cache-version gcn --seeds 0:5 --archived-training-order --device cuda:0
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/reproduce_validation_selection.py --initial-selection
python scripts/reproduce_validation_selection.py --device cuda:0
```

The initial search uses seed-0 out-of-fold scores from the first command. In `results/validation_selection/`, `initial_validation.csv` reports the change from the GCN in each assay's official validation metric, reversing the sign for MAE. `initial_means.csv` averages these changes in their original units. The preprocessing options bound the descriptors at the training percentiles (1st and 99th, `clip`), the training extrema (`noclip`), or the percentiles for RDKit 2D features and the extrema for all others (`typeaware`). The later eight-penalty check uses normalized regret. For the upper block of Table S4, see the seed 1–5 `fit-matched` and `summarize` commands below and their `validation_regret.csv` and `penalty_choices.csv` outputs.

The last command reads the 110 training-only caches and defaults to CPU if `--device` is omitted. `figure3_dili.csv` records which penalty won each draw and its rank on the sampled, remaining and test compounds. The accompanying Figure 3 inputs summarize penalty counts and test losses. `figure3_assays.csv` gives percentage increases in test loss relative to tuning on the full validation set, calculated from each assay's mean losses.

`scores.csv` gives Table 2, `wins.csv` gives Table S36 and `all_scores.csv` retains the full grid for all four methods. The `Stack` key denotes Stacking IS. `assays.csv` contains the unnormalized scores. `terms.csv` gives mean differences and paired intervals over assays. Positive differences favor the first setting in the manuscript, with MAE differences expressed in percentage points relative to fixed descriptor ridge. `audit_split.csv` includes unrestricted 16-molecule draws as a sensitivity check. `lodo.csv` gives the chosen penalties for seeds 0–4, `pk_scores.csv` the original and log-scale fits, and `s4_draws.csv.gz` and `s4_summary.csv` the excess losses relative to the fixed setting.

### 3. Refitting and official fusion (Table 4, Tables S3, S29 and S37)

```bash
python scripts/refit_benchmark.py score-gric --cache-version gcn_tv_archived --out-name primary_is_archived
python scripts/refit_benchmark.py score-baselines --sel-cache gcn_archived --tv-cache gcn_tv_archived --residual-source oof
python scripts/refit_benchmark.py train-fusion --architecture dmpnn --heads fh --out-name cotrain_dmpnn --device cuda:0
python scripts/refit_benchmark.py train-fusion --architecture gin --heads add --out-name cotrain_gin --device cuda:0
python scripts/refit_benchmark.py train-fusion --architecture gat --heads mlf --out-name cotrain_gat --device cuda:0
python scripts/refit_benchmark.py consolidate primary_is_archived trainval_oof cotrain_dmpnn cotrain_gin cotrain_gat

# Official FH-GNN (commit 5c2a47bf8c93bb8fd1c533d2c531e08a73b1a6df) & Official MLFGNN (commit e18d45f8ee2d1b33aca8244d9b3888c8e785527e):
python scripts/reproduce_official_fusion_22.py fhgnn --upstream-fhgnn /path/to/FH-GNN --datasets all --device cuda:0
python scripts/reproduce_official_fusion_22.py fhgnn-tv-refit --upstream-fhgnn /path/to/FH-GNN --datasets all --device cuda:0
python scripts/reproduce_official_fusion_22.py mlfgnn --upstream-mlfgnn /path/to/MLFGNN --datasets all --device cuda:0
python scripts/reproduce_official_fusion_22.py mlfgnn-tv-refit --upstream-mlfgnn /path/to/MLFGNN --datasets all --device cuda:0
```

Use the fixed descriptor and residual scores from `fit-matched` for Table 4. The official 80% refit CSVs supply the additional two columns for the 13-method ranks. Include both official implementations to match the 13-method ranks in Table S37.

```bash
python scripts/matched_controls.py fit-matched --out results/matched
python scripts/matched_controls.py summarize --input results/matched --out results/matched_summary
python scripts/refit_benchmark.py summarize-ranks \
  --matched-dir results/matched --official-dir results/official_fusion \
  --baseline results/tables/trainval_oof.csv --fh results/tables/cotrain_dmpnn_summary.csv \
  --add results/tables/cotrain_gin_summary.csv --mlf results/tables/cotrain_gat_summary.csv
```

### 4. Validation regimes and scaffold draws (Tables S15, S27, S31, S33–S34 and S42–S43)

Prepare the D-MPNN caches in section 5 and the epoch sweeps in section 6 before running the multi-model selection analyses. The full 360-split identity check also requires the Biogen GROVER files. See `expost-identities --help` for the optional input paths.

```bash
python scripts/reproduce_is_ablations_and_hpo.py val-regimes --datasets all --gpus 0
python scripts/reproduce_is_ablations_and_hpo.py catboost-hpo

python scripts/reproduce_val_selection_exact50.py exact-50draws --backbone gcn20 --datasets all --device cuda:0
python scripts/reproduce_val_selection_exact50.py exact-50draws --backbone canonical --datasets all --device cuda:0
python scripts/reproduce_val_selection_exact50.py pk-log-50draws --datasets all --device cuda:0
python scripts/reproduce_val_selection_exact50.py vdss-kurtosis --device cuda:0
```

### 5. Backbones, ridge identities and external predictors (Tables 5–6, S5, S14, S16–S20 and S25)

```bash
python scripts/reproduce_is_ablations_and_hpo.py expost-identities

for backbone in gcn gcn_wide gat sage gin gine_deep dmpnn attentivefp attentivefp_deep
do
  python scripts/train_gnn_cache.py --fit-on train --backbone "$backbone" --seeds 1:6 --archived-training-order --device cuda:0
done
python scripts/backbones.py cached-backbones --seeds 1:6
python scripts/backbones.py tuned-dmpnn --seeds 1:6 --device cuda:0
python scripts/backbones.py summarize
python scripts/expansionrx.py self-test
python scripts/expansionrx.py score --output /path/to/frozen-inputs/expansionrx

python scripts/external_predictors.py gcn-regression --device cuda:0
python scripts/external_predictors.py chemberta --device cuda:0
python scripts/external_predictors.py tdc-chemberta --device cuda:0
python scripts/external_predictors.py temporal-chemberta --device cuda:0
python scripts/external_predictors.py biogen-published-chemberta --device cuda:0
```

### 6. Residual correction, cross-fitting and outcome scales (Tables 7–9, Figures 4–6)

```bash
python scripts/reproduce_is_ablations_and_hpo.py is-ablations --datasets all --device cuda:0
python scripts/score_decomposition.py fwl --matched-dir results/matched
python scripts/score_decomposition.py alignment --matched-dir results/matched
python scripts/score_decomposition.py retention --matched-dir results/matched
python scripts/targets_and_descriptors.py direction --matched-dir results/matched --include-strong-panel
python scripts/targets_and_descriptors.py target-controls --matched-dir results/matched
python scripts/targets_and_descriptors.py mollogp --matched-dir results/matched
python scripts/targets_and_descriptors.py feature-subsets --matched-dir results/matched

python scripts/cross_fitting_and_solvers.py primary-is-vs-oof --cache-version gcn_tv_archived
python scripts/cross_fitting_and_solvers.py epoch-damping build --seeds 0:5 --device cuda:0
python scripts/cross_fitting_and_solvers.py epoch-damping score --seeds 0:5
python scripts/cross_fitting_and_solvers.py k-sensitivity --device cuda:0
python scripts/cross_fitting_and_solvers.py grouped-oof --device cpu
python scripts/cross_fitting_and_solvers.py solver --cache-version gcn_tv_archived --residual-source is

python scripts/target_scale_and_leaderboard.py kurtosis-and-log --matched-dir results/matched
python scripts/target_scale_and_leaderboard.py logit-offset --matched-dir results/matched
```

### 7. Dated TDC comparison

The snapshot includes the method names, reported scores and qualifications in Table 9. The comparison command expects score files with `dataset`, `metric`, `residual_source` and `value` columns. Supply a separate file for each refitting protocol. Table 9 also shows the better of the three methods for each assay.

```bash
python scripts/target_scale_and_leaderboard.py leaderboard --snapshot results/leaderboard_2026-07-02.csv --scores /path/to/seed_scores.csv
```
