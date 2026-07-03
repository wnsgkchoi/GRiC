# results/

Two-tier result storage (see repo README, "Reproduction"):

```
results/
  <experiment>/                 raw per-shard CSVs: <dataset>_seed<NNN>.csv   (gitignored)
      .progress.json            live heartbeat written by run_*.py            (gitignored)
  tables/                       consolidated, paper-ready tables              (COMMITTED)
      <experiment>.csv          full tidy long table (every metric, every shard)
      <experiment>_summary.csv  per (dataset, block, variant, split) mean/std over seeds
```

- **Raw shards** are resumable scratch: a `run_*.py` writes one CSV per
  `(dataset, seed)` and skips any that already exist, so an interrupted run resumes.
  They are regenerable from the GNN cache and are **not committed** (heavy dumps are
  archived on Zenodo).
- **`tables/`** is produced by `scripts/consolidate.py <experiment>` and is the only
  result artifact committed to git — the self-contained source of every reported number.

Check progress of any run with `python scripts/status.py`.
