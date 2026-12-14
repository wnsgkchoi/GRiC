# GRiC Frozen-Prediction Replay Guide

`reproduce/run.py` provides a fast, CPU-only scoring replay interface from SHA-256-verified frozen prediction bundles (~270 MB total across five study blocks) without retraining neural networks. For full training from raw data and complete Table/Figure reproduction scripts across all manuscript displays, see [`../scripts/README.md`](../scripts/README.md).

- **Zenodo Concept DOI (release series):** [`10.5281/zenodo.21169165`](https://doi.org/10.5281/zenodo.21169165) (initial `v1.0.1` archive: [`10.5281/zenodo.21237014`](https://zenodo.org/records/21237014))

---

## 1. Replay Numerical Results from Frozen Bundles

From a clean checkout of this repository, create a Python 3.11 environment and run `reproduce/run.py score`:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduce/requirements.txt
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python reproduce/run.py score all \
    --input /path/to/frozen-inputs --output /path/to/replayed-csv
```

Pass an individual study name (`tdc`, `external`, `grover`, `expansionrx`, or `chemberta`) instead of `all` to replay a single study.

| Study | Frozen Bundles | Replayed CSV Outputs |
| :--- | ---: | :--- |
| `tdc` | 110 GCN + 110 D-MPNN | Seed-level primary pure-IS and OOF metrics (`scores.csv`, `endpoint_summary.csv`), paired canonical-molecule cluster-bootstrap 95% CIs (`gcn_paired_intervals.csv`), and direct **`Table 3`** / **`Table S3`** intervals (`table_s3_summary.csv`) for `GRiC (IS)` vs. `Frozen GCN`, `Feature-only`, `Equal averaging`, `Concat`, and `Stacking (IS)`. |
| `external` | 55 Biogen + ASAP | Seed-level MAE, MSE, and Spearman $\rho$ across all 11 external assays before and after removing canonical TDC matches, plus `table7_summary.csv` reproducing every cell of **`Table 5`** (pure-IS row) and **`Table S16`** (pure-IS `GRiC` mean MAE `0.4161`, ASAP HLM `0.4050`). |
| `grover` | 60 correction + 60 coefficient | IS/OOF correction contrasts, validation weight selection, coefficient controls, five-seed wall-clock training times (`recorded_training_times.csv`), and `table_s26_grover_summary.csv` reproducing **`Table 5`** (GROVER row) and **`Table S25`** (`11/12` duplicate-excluded, `10/12` novel-scaffold wins). |
| `expansionrx` | 90 assay–backbone–seed | Assay coverage, cell scores, original 168-row `macro_effects.csv`, extended 186-row `macro_effects_s18.csv` (including `gric_vs_feature`), and `table_s18_summary.csv` reproducing every cell of **`Table 5`** (ExpansionRx row) and **`Table S19`**. |
| `chemberta` | 110 TDC + 55 external + 9 temporal + 30 Biogen pub. | Seed-level metrics and canonical-molecule cluster-bootstrap 95% CIs across all 22 TDC endpoints (`tdc_chemberta_seeds.csv`, `table_s19_tdc_chemberta_intervals.csv`, `tdc_chemberta_logit_intervals.csv` for **`Table S18`**), all 11 external Biogen/ASAP assays (`ext_chemberta_seeds.csv`, `table_s14_ext_chemberta_intervals.csv` for **`Table 5`**, **`Table S17`**, and **`Table S24`**), scarce unique-molecule temporal adaptation across 9 OpenADMET-ExpansionRx assays (`temporal_chemberta_assays.csv`, `temporal_chemberta_macro.csv` for **`Table 5`** and **`Table S20`**), and Biogen's published splits matching GROVER (`biogen_published_chemberta_summary.csv` for **`Table 5`** and **`Table S25`**). |

### Self-Contained Vendored Scoring Engines

No local `Revision/` workspace directory is required. The five unmodified historical scoring modules verified against `manifest.json` and `prediction_seal.json` SHA-256 digests are vendored directly under `reproduce/engines/`:

```text
reproduce/engines/run_uncertainty.py        (manifest key: Revision/phase_1/run_uncertainty.py)
reproduce/engines/grover_reporting.py       (manifest key: Revision/phase_1/research_oof12h_20261115_0720/scripts/reporting.py)
reproduce/engines/e1_reporting.py           (manifest key: Revision/phase_1/research_final12h_20261111_2024/scripts/reporting.py)
reproduce/engines/expansionrx_run.py        (manifest key: Revision/phase_1/anchor_label_budget_20261119/run.py)
reproduce/engines/expansionrx_score.py      (manifest key: Revision/phase_1/anchor_label_budget_20261119/score.py)
reproduce/engines/EXPANSIONRX_PROTOCOL.md
```

*(Note: The files inside `reproduce/engines/` are cryptographically sealed artifacts preserved byte-for-byte so `manifest.json` and `prediction_seal.json` SHA-256 checks succeed without modification.)*

Both the replay runner and the standalone ExpansionRx script accept the staged public bundle directly and produce byte-identical `table_s18_summary.csv` outputs:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python reproduce/run.py score expansionrx \
    --input /path/to/frozen-inputs --output /path/to/replayed-csv

OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python scripts/reproduce_tabS18_expansionrx.py score \
    --output /path/to/frozen-inputs/expansionrx
```

---

## 2. Stage Frozen Bundles (Author Packaging Utility)

For authors packaging retained run directories into the ~270 MB Zenodo replay archive:

```bash
python reproduce/run.py snapshot all --output /path/to/frozen-inputs
```

---

## 3. Standalone Training & Revision Experiment Entry Points

All standalone numerical experiment runners (`ChemBERTa-77M-MTR`, `ExpansionRx`, Canonical GCN, Official FH-GNN / Official MLFGNN 22-endpoint refits, exact `7:1:2` 50-draw & $\ln(y)$ validation-selection audits, Dual-GCN IS ablations, CatBoost HPO, and Proposition 1–2 checks) are implemented as pure result-producing CLI scripts under `scripts/` (full index in [`../scripts/README.md`](../scripts/README.md)):

```bash
python scripts/prepare_tdc_data.py --datasets all --seeds 0:6
python scripts/reproduce_canonical_gcn.py train --datasets all --device cuda:0
python scripts/reproduce_val_selection_exact50.py exact-50draws --backbone gcn20 --datasets all --device cuda:0
python scripts/reproduce_val_selection_exact50.py pk-log-50draws --datasets all --device cuda:0
python scripts/reproduce_is_ablations_and_hpo.py is-ablations --datasets all --device cuda:0
python scripts/reproduce_is_ablations_and_hpo.py expost-identities
python scripts/reproduce_tab7_fig7_external_chemberta.py chemberta --device cuda:0 --output-dir results/chemberta
python scripts/reproduce_tabS18_expansionrx.py self-test
python scripts/reproduce_fig6_tabS5_unseen_calibration.py --matched-dir results/matched
```
