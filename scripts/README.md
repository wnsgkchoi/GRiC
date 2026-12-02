# Experiment guide

Run the commands from the repository root after installing the benchmark environment and the editable package as described in the [main README](../README.md). The primary analysis scores a train-plus-validation GCN on TDC's held-out scaffold test set. The fresh matched experiments train their own GCNs. Keep the two sets of predictions in distinct directories.

## In-sample and out-of-fold targets

The primary example in the main README trains one GCN. To compare the two residual targets on that same GCN, add three fold fits and then score both targets. This preserves the final GCN scores already in the cache.

```bash
python scripts/build_gnn_cache.py --datasets dili --seeds 1 --with-oof --device cpu
python scripts/run_primary.py --datasets dili --seeds 1
python scripts/run_primary.py --datasets dili --seeds 1 --residual-source oof
python scripts/consolidate.py primary_is primary_oof
```

To reconstruct the original benchmark GCN, use the historical fold-first training order. Use separate names for its caches and results. For the full benchmark run

```bash
python scripts/prepare_data.py --datasets all --seeds 1:6
python scripts/build_gnn_cache.py --fit-on train --cache-version gcn_archived --archived-training-order --device cuda:0
python scripts/build_gnn_cache.py --fit-on trainval --cache-version gcn_tv_archived --archived-training-order --device cuda:0
python scripts/run_primary.py --cache-version gcn_tv_archived --out-name primary_is_archived
python scripts/run_trainval.py --sel-cache gcn_archived --tv-cache gcn_tv_archived --residual-source oof
python scripts/run_cotrain.py --architecture dmpnn --heads fh,concat --out-name cotrain_dmpnn
python scripts/run_cotrain.py --architecture gin --heads add --out-name cotrain_gin
python scripts/run_cotrain.py --architecture gat --heads mlf --out-name cotrain_gat
python scripts/consolidate.py primary_is_archived trainval_oof cotrain_dmpnn cotrain_gin cotrain_gat
python scripts/Revision_primary_ranks.py --cache gcn_tv_archived \
  --baseline results/tables/trainval_oof.csv --fh results/tables/cotrain_dmpnn_summary.csv \
  --add results/tables/cotrain_gin_summary.csv --mlf results/tables/cotrain_gat_summary.csv
```

The ranking script recomputes the IS score on the common frozen GCN. The historical baseline CSV supplies the original comparators and the OOF reference. The three co-trained comparators are local method-family reconstructions with their own backbones. Use the FH-GNN upstream check below for its official implementation. Hardware and numerical library versions can affect exact replay.

## Matched experiments

Each command below defaults to the reported endpoint and seed coverage of that analysis. To try the full matched procedure on one endpoint first, add `--datasets dili --seeds 1` to the matched producer and its consumers.

```bash
python scripts/Revision_matched.py
python scripts/Revision_summarize.py --input results/revision_matched
python scripts/Revision_classification_diagnostics.py --matched results/revision_matched
python scripts/Revision_correction_diagnostics.py --matched-dir results/revision_matched
python scripts/Revision_readout_controls.py --cache-root results/revision_matched
python scripts/Revision_fitting_size.py
```

| Script | Inputs and output |
|---|---|
| `Revision_matched.py` | Fits train-only and train-plus-validation GCNs and matched readouts. Writes GNN outputs, validation curves, endpoint metrics and paired test predictions per seed. |
| `Revision_summarize.py` | Uses the matched outputs for leave-one-endpoint-out penalty selection and paired test intervals. |
| `Revision_classification_diagnostics.py` | Uses the matched binary predictions for clipping, loss changes and decision retention at three thresholds. |
| `Revision_correction_diagnostics.py` | Uses the matched GCNs for residual alignment, correction-label budgets and MolLogP refits. |
| `Revision_readout_controls.py` | Uses both matched GCN caches to compare extra inputs and validation-selected mixture weights. |
| `Revision_fitting_size.py` | Refits the GCN and readouts within six endpoints as the available fitting set is reduced. |
| `Revision_log_target.py` | Retrains GCNs for the original and log-transformed labels on the four positive Spearman endpoints. |
| `Revision_dataset_distributions.py` | Reads the prepared TDC splits and writes per-endpoint, per-seed class balances and regression distributions. |

## Additional controls

For train-only GCN and D-MPNN analyses, prepare seeds 0 through 4 and build the two historical GNN configurations. The TDC controls can be run directly with the commands below.

```bash
python scripts/prepare_data.py --datasets all --seeds 0:5
python scripts/run_epoch_sweep.py build --only gcn_ep40,dmpnn_ep100 --seeds 0:5 --device cuda:0
python scripts/Revision_direction_controls.py
python scripts/Revision_direction_controls.py --analysis oof-budget
python scripts/Revision_joint_inputs.py
```

| Script | Scope and required inputs |
|---|---|
| `Revision_direction_controls.py` | Compares corrections trained on residuals or labels at matched magnitude, refits feature-family controls, and evaluates OOF correction-label budgets. |
| `Revision_joint_inputs.py` | Uses the same backbones to measure the effect of adding a graph embedding or a score offset to the readout. |
| `Revision_solver.py` | Compares the direct ridge solver with full-batch L-BFGS on the same objective. The reported timing control uses OOF scores, e.g. `--cache-version gcn_tv_archived`. |
| `Revision_checkpoint_fit.py` and `Revision_checkpoint_width.py` | Refit the GNNs for the checkpoint and width study, calculate paired scores and intervals, then aggregate the results. |
| `Revision_leaderboard.py` | Compares the generated primary scores with the dated public leaderboard snapshot. |
| `run_*.py` | Original experiment drivers for backbone, epoch and penalty sensitivity, model combinations, corrector weights, ablations and prediction recovery. Consult each driver's help for its cache requirements. |

The checkpoint study starts from the TDC splits and features for seeds 1–5.

```bash
python scripts/Revision_checkpoint_fit.py fit --bank results/checkpoint_bank --device cuda:0
python scripts/Revision_checkpoint_fit.py score --bank results/checkpoint_bank --out results/checkpoint_exports
python scripts/Revision_checkpoint_width.py --scores results/checkpoint_exports/training_scores.csv --contrasts results/checkpoint_exports/training_contrasts.csv --out results/checkpoint_summary
```

The optional PharmaBench analyses use the study’s fixed evaluation roster, which excludes overlapping structures from 66 earlier molecular lists. Replaying those rows requires the roster and four companion inputs (molecular features and splits, full-fit banks, OOF banks and held-out labels). This code release does not distribute those files. The five layouts are described in `Revision_direction_controls.py --help`. [Versioned PharmaBench source data](https://github.com/mindrank-ai/PharmaBench/tree/16a5258ecbd3917c1eae2dcd739d6534d3041ac3)

The original GNN-favorable recovery analysis reads the molecule-level predictions generated by `run_mechanism.py`. Run that driver before `run_decomp_recovery.py`. For legacy drivers that require `gcn` and `gcn_tv` by name, use a separate `RECAP_CACHE_ROOT` and build both caches there with `--archived-training-order`.

For the leaderboard snapshot used in the original comparison, run the following commands in a clone with the original release tag.

```bash
mkdir -p results
git show GRiC_v1.0.1:results/tables/leaderboard_comparison.csv > results/leaderboard_2026_07_02.csv
python scripts/Revision_leaderboard.py --snapshot results/leaderboard_2026_07_02.csv --scores results/primary_is_archived
```

## External assays and predictors

Prepare the TDC source tables once (`prepare_data.py --datasets dili --seeds 1` suffices for the raw tables). The two external dataset drivers retrieve their checksum-verified public sources. `Revision_external_common.py` supplies their shared feature, graph and data routines.

```bash
python scripts/Revision_external_classification.py --dataset bace --seeds 1 --device cpu
python scripts/Revision_external_regression.py --source biogen --seeds 1 --device cpu
```

Classification covers BACE, ClinTox and SIDER. Regression covers the Biogen and ASAP ADME assays. The drivers report per-assay results and evaluate whether restricting overlap with TDC changes the comparison.

`Revision_train_fh.py` builds scores for the four supported TDC endpoints using a separate checkout of the official FH-GNN repository at the commit given in its help. Run it for each supported endpoint and seeds 1 through 5 with a common `--output-dir`. Use `Revision_backbone_checks.py fh --bank <output-dir> --output <scores.csv>` to fit the correctors. The `grover` subcommand uses aligned GROVER output banks, held-out prediction records, assay features and job timings. Each subcommand lists its required inputs. [Official FH-GNN implementation](https://github.com/shuoliu0-0/FH-GNN)


For GROVER, install the optional dependency with `python -m pip install descriptastorus==2.8.0`, check out the official repository at `40b6d97098e4508687912f3c05eca369fc2c6213` and obtain its GROVERbase checkpoint. The training script verifies the checkout, pretrained weight checksum and public Biogen inputs. The following commands build the necessary scores and timing records for the graph and fusion variants. [Official GROVER source and checkpoint](https://github.com/tencent-ailab/grover)

```bash
python scripts/Revision_train_grover.py --upstream /path/to/grover --checkpoint /path/to/grover_base.pt --output-dir results/grover
python scripts/Revision_backbone_checks.py grover --bank results/grover/bank --assays results/grover/assays --test-dir results/grover/test --jobs results/grover/jobs --output results/grover_scores.csv
```
