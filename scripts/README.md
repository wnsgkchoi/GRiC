# Manuscript Experiment Reproduction Guide

Every script in `scripts/` follows PEP 8 naming and outputs purely numerical results (CSV tables and `.npz` prediction caches, with no plotting or LaTeX-table builders). Several scripts preserve initial `v1.0.1` CLI filenames for backward compatibility across releases; the index below maps all 16 public CLI scripts cleanly to the revised manuscript (`Tables 1–7`, `Tables S1–S31`, and the numerical data underlying `Figures 3–7` and `Figures S1–S5`). Run all commands from the repository root after installing the environment described in [`../README.md`](../README.md).

---

## Revised Manuscript & Supplement Index

| Manuscript Display | Experiment Description | Script & Subcommand |
| :--- | :--- | :--- |
| **Table S1**, **Table S2**, **Additional file 2** | Download 22 TDC ADMET datasets (SHA-256 verified), build scaffold splits, extract 2,738 RDKit descriptors (`ECFP4`, `MACCS`, `Avalon`, `ErG`, `RDKit 2D`), and summarize split/target distributions | `prepare_tdc_data.py --write-distributions` |
| *Stage-1 GNN caches* | Train & cache frozen 20-epoch GCN, D-MPNN-50, and 9 additional TDC Stage-1 architectures (`train` or `trainval`, optional `--with-oof`) | `train_gnn_cache.py` |
| **Table 1**, **Table S26** | Five-switch taxonomy unifying 17 combiners alongside exact Frisch–Waugh–Lovell identities | `reproduce_tab2_primary_benchmark.py`, `reproduce_tab3_matched_and_penalties.py` |
| **Table 2**, **Figure 3d**, **Table S27**, **Table S15** | Multi-cohort IS benchmark across fixed presets, `n_val=16`, and full validation (linear, KRR, LightGBM, four-term regret decomposition), plus CatBoost HPO audit | `reproduce_is_ablations_and_hpo.py val-regimes`, `reproduce_is_ablations_and_hpo.py catboost-hpo`, `reproduce_canonical_gcn.py analyze` |
| **Figure 3a–c, e**, **Table S31** | Exact `7:1:2` Murcko-scaffold 50-draw NSR/P10/Median/P90 audit (`gcn20` & `canonical`), VDss/PK transform plateau checks, and parameter-free pharmacokinetic `ln(y)` exact 50-draw audit | `reproduce_val_selection_exact50.py exact-50draws`, `vdss-kurtosis`, `pk-log-50draws` |
| **Table 3**, **Tables S3, S29**, **Figure S5** | Primary 22-endpoint TDC benchmark (`20-ep GCN`, 80% Train+Valid refits), paired 95% CIs, `-style` fusion reconstructions, and Official FH-GNN / Official MLFGNN 22-endpoint val-ES & 80% Train+Valid refits + GRiC IS add-ons | `reproduce_tab2_primary_benchmark.py`, `reproduce_official_fusion_22.py` |
| **Table 4**, **Tables S14, S28, S30**, **Figure S1** | Dual-GCN evaluation (`CanonicalGCN` train/analyze + 11 cached TDC GNNs), tuned D-MPNN add-on, and Small-Clf-8 score-compression & regularization sensitivity | `reproduce_canonical_gcn.py train/analyze/alpha-sensitivity`, `reproduce_tab6_backbones_and_fhgnn.py` |
| **Table 5**, **Figure 4**, **Tables S5, S16–S20, S25** | 42-assay complementarity, Proposition 1–2 360-split float64 verification & 5,000-resample endpoint bootstrap 95% CIs for `alpha*`, Biogen/ASAP external ADME, ChemBERTa-77M-MTR, ExpansionRx, GROVER-100M, and `N_cal` unseen calibration | `reproduce_is_ablations_and_hpo.py expost-identities`, `reproduce_fig6_tabS5_unseen_calibration.py`, `reproduce_tabS18_expansionrx.py`, `reproduce_tab7_fig7_external_chemberta.py` |
| **Table 6**, **Figures 5–6**, **Tables S4, S6–S13** | Seven-axis Dual-GCN IS ablations (corrector learners, direction/matched-RMS, fixed-linear controls, descriptor families, `clip_eps` & `LogitOffset`, penalty/LODO/GCV/LOOCV, log-target refits, and Cholesky vs L-BFGS) | `reproduce_is_ablations_and_hpo.py is-ablations`, `reproduce_tab3_matched_and_penalties.py`, `reproduce_fig4_fig5_fwl_and_size.py`, `reproduce_tab4_direction_and_features.py`, `reproduce_fig9_fig10_boundaries_leaderboard.py` |
| **Figure 7**, **Tables S21–S24** | In-sample (`1x`) vs 3-fold out-of-fold (`4x`) residual contraction across 6 backbones, `K in {3,5,10}`, grouped OOF, Official FH-GNN OOF, and ChemBERTa OOF | `reproduce_fig8_oof_ablation_and_solver.py`, `reproduce_tab7_fig7_external_chemberta.py` |
| **Table 7**, **Table S28** | Public TDC ADMET leaderboard snapshot comparison (20-epoch and Canonical GCN) | `reproduce_fig9_fig10_boundaries_leaderboard.py leaderboard`, `reproduce_canonical_gcn.py analyze` |

*(Helper modules prefixed with an underscore — `_experiment_shards.py` and `_external_datasets.py` — provide shared shard I/O and checksum-verified external dataset loaders.)*

---

## Step-by-Step Commands by Study Block

### 1. Data Preparation & Stage-1 Backbones

```bash
python scripts/prepare_tdc_data.py --datasets all --seeds 0:6 --write-distributions
python scripts/train_gnn_cache.py --fit-on train --cache-version gcn_archived --archived-training-order --device cuda:0
python scripts/train_gnn_cache.py --fit-on trainval --cache-version gcn_tv_archived --archived-training-order --device cuda:0

# Canonical 77-d GCN (val_es, internal 90/10 clean_es, and epoch snapshots 20..100) across seeds 0..4:
python scripts/reproduce_canonical_gcn.py train --datasets all --device cuda:0
python scripts/reproduce_canonical_gcn.py analyze
python scripts/reproduce_canonical_gcn.py alpha-sensitivity --datasets all --device cuda:0
```

### 2. Primary 22-Endpoint Benchmark & Official Fusion Refits (Table 3, Tables S3, S29)

```bash
python scripts/reproduce_tab2_primary_benchmark.py score-gric --cache-version gcn_tv_archived --out-name primary_is_archived
python scripts/reproduce_tab2_primary_benchmark.py score-baselines --sel-cache gcn_archived --tv-cache gcn_tv_archived --residual-source oof
python scripts/reproduce_tab2_primary_benchmark.py train-fusion --architecture dmpnn --heads fh --out-name cotrain_dmpnn --device cuda:0
python scripts/reproduce_tab2_primary_benchmark.py train-fusion --architecture gin --heads add --out-name cotrain_gin --device cuda:0
python scripts/reproduce_tab2_primary_benchmark.py train-fusion --architecture gat --heads mlf --out-name cotrain_gat --device cuda:0
python scripts/reproduce_tab2_primary_benchmark.py consolidate primary_is_archived trainval_oof cotrain_dmpnn cotrain_gin cotrain_gat

# Official FH-GNN (commit 5c2a47bf8c93bb8fd1c533d2c531e08a73b1a6df) & Official MLFGNN (commit e18d45f8ee2d1b33aca8244d9b3888c8e785527e):
python scripts/reproduce_official_fusion_22.py fhgnn --upstream-fhgnn /path/to/FH-GNN --datasets all --device cuda:0
python scripts/reproduce_official_fusion_22.py fhgnn-tv-refit --upstream-fhgnn /path/to/FH-GNN --datasets all --device cuda:0
python scripts/reproduce_official_fusion_22.py mlfgnn --upstream-mlfgnn /path/to/MLFGNN --datasets all --device cuda:0
python scripts/reproduce_official_fusion_22.py mlfgnn-tv-refit --upstream-mlfgnn /path/to/MLFGNN --datasets all --device cuda:0
```

### 3. Validation-Selection Audits & Exact 7:1:2 50-Draw Suite (Table 2, Figure 3, Tables S15, S27, S31)

```bash
python scripts/reproduce_is_ablations_and_hpo.py val-regimes --datasets all --gpus 0
python scripts/reproduce_is_ablations_and_hpo.py catboost-hpo

python scripts/reproduce_val_selection_exact50.py exact-50draws --backbone gcn20 --datasets all --device cuda:0
python scripts/reproduce_val_selection_exact50.py exact-50draws --backbone canonical --datasets all --device cuda:0
python scripts/reproduce_val_selection_exact50.py pk-log-50draws --datasets all --device cuda:0
python scripts/reproduce_val_selection_exact50.py vdss-kurtosis --device cuda:0
```

### 4. Matched Combiners, Proposition 1–2 Identities, External ADME & Pretrained Encoders (Tables 4–5, Figure 4, Tables S5, S16–S20, S25)

```bash
python scripts/reproduce_tab3_matched_and_penalties.py fit-matched --out results/matched
python scripts/reproduce_tab3_matched_and_penalties.py summarize --input results/matched --out results/matched_summary
python scripts/reproduce_is_ablations_and_hpo.py expost-identities

python scripts/reproduce_tab6_backbones_and_fhgnn.py cached-backbones --seeds 0:5
python scripts/reproduce_tab6_backbones_and_fhgnn.py tuned-dmpnn --seeds 0:5 --device cuda:0
python scripts/reproduce_fig6_tabS5_unseen_calibration.py --matched-dir results/matched
python scripts/reproduce_tabS18_expansionrx.py self-test
python scripts/reproduce_tabS18_expansionrx.py score --output /path/to/frozen-inputs/expansionrx

python scripts/reproduce_tab7_fig7_external_chemberta.py gcn-regression --device cuda:0
python scripts/reproduce_tab7_fig7_external_chemberta.py chemberta --device cuda:0
python scripts/reproduce_tab7_fig7_external_chemberta.py tdc-chemberta --device cuda:0
python scripts/reproduce_tab7_fig7_external_chemberta.py temporal-chemberta --device cuda:0
python scripts/reproduce_tab7_fig7_external_chemberta.py biogen-published-chemberta --device cuda:0
```

### 5. Dual-GCN 7-Axis IS Ablations, IS vs OOF Contraction & Boundaries (Tables 6–7, Figures 5–7, Tables S4, S6–S13, S21–S24)

```bash
python scripts/reproduce_is_ablations_and_hpo.py is-ablations --datasets all --device cuda:0
python scripts/reproduce_tab4_direction_and_features.py direction --matched-dir results/matched --include-strong-panel
python scripts/reproduce_tab4_direction_and_features.py target-controls --matched-dir results/matched
python scripts/reproduce_tab4_direction_and_features.py mollogp --matched-dir results/matched
python scripts/reproduce_tab4_direction_and_features.py feature-subsets --matched-dir results/matched

python scripts/reproduce_fig8_oof_ablation_and_solver.py primary-is-vs-oof --cache-version gcn_tv_archived
python scripts/reproduce_fig8_oof_ablation_and_solver.py epoch-damping build --seeds 0:5 --device cuda:0
python scripts/reproduce_fig8_oof_ablation_and_solver.py epoch-damping score --seeds 0:5
python scripts/reproduce_fig8_oof_ablation_and_solver.py k-sensitivity --device cuda:0
python scripts/reproduce_fig8_oof_ablation_and_solver.py grouped-oof --device cpu
python scripts/reproduce_fig8_oof_ablation_and_solver.py solver --cache-version gcn_tv_archived --residual-source is

python scripts/reproduce_fig9_fig10_boundaries_leaderboard.py kurtosis-and-log --matched-dir results/matched
python scripts/reproduce_fig9_fig10_boundaries_leaderboard.py logit-offset --matched-dir results/matched
```
