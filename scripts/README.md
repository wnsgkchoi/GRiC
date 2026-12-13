# Manuscript Experiment Reproduction Guide

Every script in `scripts/` follows PEP 8 naming and maps directly to the Tables and Figures in the manuscript and Additional file 1. Run all commands from the repository root after installing the benchmark environment described in [`../README.md`](../README.md).

---

## Complete Table & Figure Mapping Index

| Manuscript Display | Experiment Description | Script & Subcommand |
| :--- | :--- | :--- |
| **Table S1**, **Table S2**, **Additional file 2** | Download 22 TDC ADMET datasets (SHA-256 verified), build 5-seed scaffold splits, extract 2,738 RDKit descriptors, and summarize split/target distributions | `prepare_tdc_data.py --write-distributions` |
| *Stage-1 GNN caches* | Train & cache frozen Stage-1 GNN backbones (`train` or `trainval`, optional `--with-oof`) | `train_gnn_cache.py` |
| **Table 2** | 11-method primary TDC benchmark (tuned linear baselines, fixed-$\lambda$ Feature-only, co-trained fusion reconstructions, pure-IS GRiC, and cohort-size mean ranks) | `reproduce_tab2_primary_benchmark.py` |
| **Table 3**, **Figures 2–3**, **Tables S3, S7, S8, S11** | Matched squared-error $\lambda=3000$ readouts, paired cluster-bootstrap 95% CIs, convex mixtures, LOEO penalty selection, dense $[600, 10000]$ path, and GCV / LOOCV | `reproduce_tab3_matched_and_penalties.py` |
| **Figures 4–5**, **Table S4**, **Figures S1–S2** | FWL variance-ratio decomposition ($\mathrm{Var}(p_\perp)/\mathrm{Var}(p)$, $\gamma^*$), signed error alignment $2\overline{eg}-\overline{g^2}$, binary decision retention, and nested subsampling down to $n=100$ | `reproduce_fig4_fig5_fwl_and_size.py` |
| **Table 4**, **Tables S6, S9, S10** | Equal-RMS residual-vs-label direction controls (20-ep GCN & 40-ep GCN + 100-ep D-MPNN), Centered/Self-$h$/Permuted controls, `MolLogP` refits, descriptor subsets ($\lambda \propto d_{\mathrm{act}}$), and block-normalized ridge | `reproduce_tab4_direction_and_features.py` |
| **Figure 6**, **Table S5** | Post-deployment adaptation on $C \in \{16, 32, 64, 128, 256\}$ unseen TDC validation assay rows (`GRiC`, `Free-γ`, `Clip-γ`, `Shrink-γ`, Brier/MAE loss and official TDC metrics under `--penalty-policy {sum3000,mean3}`, within-draw preprocessing) | `reproduce_fig6_tabS5_unseen_calibration.py` |
| **Table S18** | Locked-protocol OpenADMET-ExpansionRx temporal-split label-budget checks across 9 assays $\times$ GCN & D-MPNN (`prepare`..`score` or replay-bundle `score`) | `reproduce_tabS18_expansionrx.py` |
| **Table 5**, **Table S12** | TDC-overlap-filtered cross-assay surrogate adaptation of `ADMET-AI v2.0.0` across 10 external Biogen & ASAP assays, scarce budgets, and `ASAP KSOL` $\log_{10}(1+c)$ concentration-transform sensitivity | `reproduce_tab5_admetai.py` |
| **Table 6**, **Tables S13, S24**, **Figure 8c** | Nine cached GNN architectures + same-split Feature-only, validation-tuned D-MPNN add-on, and official 100-epoch `FH-GNN` | `reproduce_tab6_backbones_and_fhgnn.py` |
| **Tables 7–9**, **Figure 7**, **Tables S14, S19, S20, S25, S26**, **Figure S3** | External Biogen/ASAP 20-epoch GCN benchmarks, MoleculeNet subsampling budgets (`BACE`, `ClinTox`, `SIDER`), fine-tuned `ChemBERTa-77M-MTR` across 11 external assays, all 22 TDC endpoints, and Biogen's published splits matching GROVER (`biogen-published-chemberta`), plus scarce unique-molecule temporal adaptation across 9 OpenADMET-ExpansionRx assays | `reproduce_tab7_fig7_external_chemberta.py` |
| **Table 9**, **Sections 3.2–3.4, 4**, **Tables S5, S26** | Cross-panel fixed-slope sensitivity ($\gamma_0 \in \{0.50, 0.75\}$ and LOPO checks), Biogen validation-split usage (`Selector` vs $\hat\gamma_{\mathrm{val}}$ vs Stage-2 `Pool GRiC`/`Pool Free` across checkpoint-reused and untouched panels), pretrained $\mathrm{Var}(p_\perp)/\mathrm{Var}(p)$, retrospective panel excess-loss summaries (16-assay bootstrap 95% CIs, GROVER vs ChemBERTa model-family stratifications, and 40 evaluations), unseen adaptation endpoint-bootstrap 95% CIs, cohort-size $p$-values, and Solubility congeneric scaffold & Morgan Tanimoto $\ge 0.5$ close-analog checks | `reproduce_tab9_regime_diagnostics.py` |
| **Figure 8a,b**, **Tables S21, S22, S23, S26, S27** | Pure-IS Cholesky vs float64 L-BFGS & mini-batch gradient-trained linear readouts (`Table S21`), direct IS vs 3-fold OOF (`Table S22`), `{10..100}`-epoch GCN/D-MPNN self-damping contraction (`Table S23`), GROVER on six Biogen assays (`Table S26`, `reproduce/run.py score grover`), and $K \in \{3, 5, 10\}$ fold sensitivity (`Table S27`) | `reproduce_fig8_oof_ablation_and_solver.py` |
| **Figures 9–10**, **Tables S15, S16, S17** | Regression target kurtosis vs $\lambda^*$ & $\ln y$ refits (`Table S15`), binary probability clipping & `LogitOffsetGRiC` L-BFGS BCE controls (`Table S16`), and 2026-07-02 TDC leaderboard comparison (`Table S17`) | `reproduce_fig9_fig10_boundaries_leaderboard.py` |

*(Helper modules prefixed with an underscore — `_experiment_shards.py` and `_external_datasets.py` — provide shared shard I/O and checksum-verified external dataset loaders.)*

---

## Step-by-Step Commands by Manuscript Section

### 1. Data Preparation & Primary TDC Benchmark (Section 3.1; Table 2, Table S1, Table S2)

```bash
python scripts/prepare_tdc_data.py --datasets all --seeds 1:6 --write-distributions
python scripts/train_gnn_cache.py --fit-on train --cache-version gcn_archived --archived-training-order --device cuda:0
python scripts/train_gnn_cache.py --fit-on trainval --cache-version gcn_tv_archived --archived-training-order --device cuda:0

python scripts/reproduce_tab2_primary_benchmark.py score-gric --cache-version gcn_tv_archived --out-name primary_is_archived
python scripts/reproduce_tab2_primary_benchmark.py score-baselines --sel-cache gcn_archived --tv-cache gcn_tv_archived --residual-source oof
python scripts/reproduce_tab2_primary_benchmark.py train-fusion --architecture dmpnn --heads fh --out-name cotrain_dmpnn --device cuda:0
python scripts/reproduce_tab2_primary_benchmark.py train-fusion --architecture gin --heads add --out-name cotrain_gin --device cuda:0
python scripts/reproduce_tab2_primary_benchmark.py train-fusion --architecture gat --heads mlf --out-name cotrain_gat --device cuda:0
python scripts/reproduce_tab2_primary_benchmark.py consolidate primary_is_archived trainval_oof cotrain_dmpnn cotrain_gin cotrain_gat

python scripts/reproduce_tab2_primary_benchmark.py summarize-ranks \
    --cache gcn_tv_archived \
    --baseline results/tables/trainval_oof.csv \
    --fh results/tables/cotrain_dmpnn_summary.csv \
    --add results/tables/cotrain_gin_summary.csv \
    --mlf results/tables/cotrain_gat_summary.csv
```

### 2. Matched Linear Comparisons & Penalty Selection (Section 3.1; Table 3, Figures 2–3, Tables S3, S7, S8, S11)

```bash
python scripts/reproduce_tab3_matched_and_penalties.py fit-matched --out results/matched
python scripts/reproduce_tab3_matched_and_penalties.py summarize --input results/matched --out results/matched_summary
python scripts/reproduce_tab3_matched_and_penalties.py mixtures --cache-root results/matched
python scripts/reproduce_tab3_matched_and_penalties.py dense-grid-gcv --matched-dir results/matched
```

### 3. FWL Decomposition, Sample-Size Trends, Direction Controls & Descriptor Families (Section 3.2; Table 4, Figures 4–5, Tables S4, S6, S9, S10, Figures S1–S2)

```bash
python scripts/reproduce_fig4_fig5_fwl_and_size.py fwl --matched-dir results/matched
python scripts/reproduce_fig4_fig5_fwl_and_size.py alignment --matched-dir results/matched
python scripts/reproduce_fig4_fig5_fwl_and_size.py retention --matched-dir results/matched
python scripts/reproduce_fig4_fig5_fwl_and_size.py subsampling --out results/subsampling

# Optional strong two-backbone panel (40-ep GCN + 100-ep D-MPNN on seeds 0..4) for Table 4:
python scripts/prepare_tdc_data.py --datasets all --seeds 0:5
python scripts/reproduce_fig8_oof_ablation_and_solver.py epoch-damping build --only gcn_ep40,dmpnn_ep100 --seeds 0:5 --device cuda:0

python scripts/reproduce_tab4_direction_and_features.py direction --matched-dir results/matched --include-strong-panel
python scripts/reproduce_tab4_direction_and_features.py target-controls --matched-dir results/matched
python scripts/reproduce_tab4_direction_and_features.py mollogp --matched-dir results/matched
python scripts/reproduce_tab4_direction_and_features.py feature-subsets --matched-dir results/matched
```

### 4. Unseen Label Calibration, ExpansionRx & ADMET-AI v2 (Section 3.3; Table 5, Figure 6, Tables S5, S12, S18)

```bash
python scripts/reproduce_fig6_tabS5_unseen_calibration.py --matched-dir results/matched
python scripts/reproduce_fig6_tabS5_unseen_calibration.py --matched-dir results/matched --penalty-policy mean3 --out results/unseen_calibration_mean3.csv
python scripts/reproduce_tab5_admetai.py --device cuda:0 --output-dir results/admetai

# ExpansionRx: operator check, direct scoring of a staged replay bundle, or full pipeline from raw HuggingFace data:
python scripts/reproduce_tabS18_expansionrx.py self-test
python scripts/reproduce_tabS18_expansionrx.py score --output /path/to/frozen-inputs/expansionrx
```

### 5. Upstream Backbone Capacity, FH-GNN, External ADME & ChemBERTa-77M-MTR (Section 3.4; Tables 6–9, Figure 7, Tables S13, S14, S19, S20, S24, S25, S26, Figure S3)

```bash
# Nine cached train-only GNN backbones (seeds 0..4) and validation-tuned strong D-MPNN:
for bb in gcn gin gat sage gcn_wide attentivefp dmpnn gine_deep attentivefp_deep; do
    python scripts/train_gnn_cache.py --backbone "$bb" --fit-on train --seeds 0:5 --device cuda:0
done
python scripts/reproduce_tab6_backbones_and_fhgnn.py cached-backbones --seeds 0:5
python scripts/reproduce_tab6_backbones_and_fhgnn.py tuned-dmpnn --seeds 0:5 --device cuda:0

# Official 100-epoch FH-GNN (requires shuoliu0-0/FH-GNN checked out at commit 5c2a47bf8c93bb8fd1c533d2c531e08a73b1a6df):
for ds in ames cyp2c9_substrate_carbonmangels half_life_obach vdss_lombardo; do
    for s in 1 2 3 4 5; do
        python scripts/reproduce_tab6_backbones_and_fhgnn.py train-fhgnn --upstream /path/to/FH-GNN --dataset "$ds" --seed "$s" --device cuda:0
    done
done
python scripts/reproduce_tab6_backbones_and_fhgnn.py score-fhgnn

# External Biogen/ASAP 20-epoch GCN, MoleculeNet nested budgets, and fine-tuned ChemBERTa-77M-MTR:
python scripts/reproduce_tab7_fig7_external_chemberta.py gcn-regression --device cuda:0
python scripts/reproduce_tab7_fig7_external_chemberta.py moleculenet-budgets --device cpu
python scripts/reproduce_tab7_fig7_external_chemberta.py chemberta --device cuda:0
python scripts/reproduce_tab7_fig7_external_chemberta.py tdc-chemberta --device cuda:0
python scripts/reproduce_tab7_fig7_external_chemberta.py temporal-chemberta --device cuda:0
python scripts/reproduce_tab7_fig7_external_chemberta.py biogen-published-chemberta --device cuda:0
python scripts/reproduce_tab9_regime_diagnostics.py --out-dir results/regime_diagnostics
```

### 6. Solver Verification, In-Sample vs Out-of-Fold Ablations & Operating Boundaries (Sections 2.2, 3.5–3.6; Figures 8–10, Tables S15–S17, S21–S23, S26, S27)

```bash
python scripts/reproduce_fig8_oof_ablation_and_solver.py primary-is-vs-oof --cache-version gcn_tv_archived
python scripts/reproduce_fig8_oof_ablation_and_solver.py epoch-damping build --seeds 0:5 --device cuda:0
python scripts/reproduce_fig8_oof_ablation_and_solver.py epoch-damping score --seeds 0:5
python scripts/reproduce_fig8_oof_ablation_and_solver.py k-sensitivity --device cuda:0
python scripts/reproduce_fig8_oof_ablation_and_solver.py grouped-oof --device cpu
python scripts/reproduce_fig8_oof_ablation_and_solver.py solver --cache-version gcn_tv_archived --residual-source is
python scripts/reproduce_fig8_oof_ablation_and_solver.py gradient-linear --cache-version gcn_tv_archived --device cuda:0

python scripts/reproduce_fig9_fig10_boundaries_leaderboard.py kurtosis-and-log --matched-dir results/matched
python scripts/reproduce_fig9_fig10_boundaries_leaderboard.py logit-offset --matched-dir results/matched
git show GRiC_v1.0.1:results/tables/leaderboard_comparison.csv > results/leaderboard_2026_07_02.csv
python scripts/reproduce_fig9_fig10_boundaries_leaderboard.py leaderboard \
    --snapshot results/leaderboard_2026_07_02.csv \
    --scores results/primary_is_archived
```
