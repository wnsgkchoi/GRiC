# Scoring saved predictions

For a check using the supplied results, run `python check_results.py` from the package root. The optional scoring commands below require separate per-compound prediction bundles. The aggregate CSV files in `results/` cannot be used as substitutes.

Each study directory under `INPUT` must contain the original `manifest.json` and the prediction cells it identifies. The runner verifies the cell counts and SHA-256 digests of inputs and scoring functions. Historical source names in the manifest are identifiers. The scoring functions are included here under `engines/`. Scoring writes a new output directory.

```bash
python -m pip install -r reproduce/requirements.txt
python reproduce/run.py score all --input /path/to/INPUT --output results/recomputed
```

Use a study name in place of `all` to score a single block. `--input` still refers to the parent directory.

| Block | Prediction cells | Selected outputs |
|---|---:|---|
| `tdc` | 220 | `TableS3.csv`, paired intervals and endpoint means for the GCN and D-MPNN |
| `external` | 55 | `TableS16.csv` for Biogen and ASAP with a 20-epoch GCN |
| `grover` | 120 | `TableS25.csv`, recorded training times and comparisons with weighted averaging |
| `expansionrx` | 90 | `TableS19.csv` for the GCN and D-MPNN, with the [temporal protocol](engines/EXPANSIONRX_PROTOCOL.md) |
| `chemberta` | 204 | `TableS17.csv`, `TableS18.csv`, temporal results and published-split Biogen means |

The indexed CSVs contain the statistics underlying the tables. Some include additional metrics or use one row per contrast. For Tables S17 and S24, a canonical molecule is resampled jointly across methods and seeds. Within each draw we average the five seed-specific MAE differences with equal weights, including when test sizes differ across seeds. Training through `run.py fit tdc` or `run.py fit expansionrx` forwards options to the corresponding [study script](../scripts/README.md). The fit commands write experiment outputs. They do not distribute or regenerate the full set of original input manifests.
