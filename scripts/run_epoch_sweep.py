#!/usr/bin/env python
"""Epoch-sensitivity sweep: how GNN-only and GRiC behave on the VALIDATION split as the
GNN training budget varies, for a weak backbone (GCN) and a strong one (D-MPNN).

Answers two reviewer questions about the fixed 20-epoch budget:
  - is 20 a knife-edge or a stable operating point for GRiC?  -> GCN epoch curve
  - would a STRONG GNN trained for MANY epochs beat the weak-GCN GRiC?  -> D-MPNN epoch curve

VALIDATION-ONLY.  The GNN is trained on TRAIN and predicts VALID; the ridge corrector
(lambda=3000 FIXED -- never val-tuned, since valid IS the evaluation set here) is fit on the
train out-of-fold residuals.  The TEST split is never read.  The gnn_only / recap logic is
copied verbatim from experiments.primary.run_one and asserted byte-identical in --smoke.

Subcommands:
  build        build the missing (cache_version x dataset x seed) GNN caches, fit_on=train.
               --shard i/N partitions the missing-task list disjointly for parallel workers;
               --device cuda:0|cuda:2 pins the GPU.  Existing caches are skipped (reused).
  score        score gnn_only + recap on VALID for every grid point that has a cache; writes
               resumable per-(cache_version,dataset,seed) shards.  --shard i/N parallelizes.
  consolidate  gather shards -> results/tables/epoch_sweep.csv (+ a console summary).
  smoke        score one (dataset,seed) with BOTH this lean scorer and run_one, assert equal.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from recap.data.datasets import ADMET_DATASETS, parse_seeds  # noqa: E402
from recap.paths import GNN_CACHE_ROOT, RESULTS_ROOT  # noqa: E402

# (backbone, cache_version, architecture, n_layers, hidden_dim, epochs).  cache_version names
# match the existing on-disk caches where one already exists (gcn_ep10/gcn/gcn_ep50/gcn_ep100,
# dmpnn) so those are reused; the rest are built fit_on=train.
GRID: list[tuple] = [
    ("gcn",   "gcn_ep10",    "gcn",   2, 128, 10),
    ("gcn",   "gcn",         "gcn",   2, 128, 20),
    ("gcn",   "gcn_ep30",    "gcn",   2, 128, 30),
    ("gcn",   "gcn_ep40",    "gcn",   2, 128, 40),
    ("gcn",   "gcn_ep50",    "gcn",   2, 128, 50),
    ("gcn",   "gcn_ep100",   "gcn",   2, 128, 100),
    ("dmpnn", "dmpnn_ep10",  "dmpnn", 4, 128, 10),
    ("dmpnn", "dmpnn_ep20",  "dmpnn", 4, 128, 20),
    ("dmpnn", "dmpnn_ep30",  "dmpnn", 4, 128, 30),
    ("dmpnn", "dmpnn_ep40",  "dmpnn", 4, 128, 40),
    ("dmpnn", "dmpnn",       "dmpnn", 4, 128, 50),
    ("dmpnn", "dmpnn_ep100", "dmpnn", 4, 128, 100),
]
CV_META = {cv: (bb, ep) for (bb, cv, _a, _nl, _h, ep) in GRID}  # cache_version -> (backbone, epochs)
SHARD_DIR = RESULTS_ROOT / "epoch_sweep"

DEFAULT_ALPHA = 3000.0  # GRiC ridge corrector, FIXED (not val-tuned here)
DEFAULT_BETA = 1.0
CLIP = 1e-6


def _parse_shard(s: str) -> tuple[int, int]:
    i, n = s.split("/")
    i, n = int(i), int(n)
    if not (0 <= i < n):
        raise ValueError(f"--shard i/N needs 0<=i<N, got {s}")
    return i, n


def _datasets(arg: str) -> list[str]:
    return list(ADMET_DATASETS) if arg == "all" else [d for d in arg.split(",") if d]


# --- VALID scorer: byte-identical to experiments.primary.run_one's gnn_only & recap ---------
def score_valid(dataset: str, seed: int, cache_version: str) -> list[dict]:
    from recap.correction.residual import apply_additive, residual_target, ridge_corrector
    from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task
    from recap.eval.metrics import score_metric
    from recap.preprocess.manual import preprocess_manual

    split = load_split(dataset, seed)
    labels = load_labels(dataset, split)
    metric, task = metric_and_task(dataset)
    tr = split["split"].to_numpy() == "train"
    va = split["split"].to_numpy() == "valid"

    h, gnn_oof, gnn_final = load_gnn_cache(cache_version, dataset, seed, split)
    if task == "classification":
        gnn_oof = np.clip(gnn_oof, CLIP, 1.0 - CLIP)
        gnn_final = np.clip(gnn_final, CLIP, 1.0 - CLIP)
    manual = preprocess_manual(load_features("all", dataset, split)[0], tr)
    resid = residual_target(labels[tr].astype(np.float64), gnn_oof[tr])
    _co_oof, co_full = ridge_corrector(manual, tr, resid, DEFAULT_ALPHA, seed + 101)
    recap_pred = apply_additive(gnn_final, co_full, DEFAULT_BETA, task)

    bb, ep = CV_META[cache_version]
    rows = []
    for variant, pred in (("gnn_only", gnn_final), ("recap", recap_pred)):
        rows.append({
            "dataset": dataset, "seed": int(seed), "backbone": bb, "epochs": int(ep),
            "cache_version": cache_version, "variant": variant, "split": "valid",
            "metric": metric, "task": task,
            "value": float(score_metric(labels[va], pred[va], metric)),
        })
    return rows


# --- subcommands ------------------------------------------------------------------------------
def cmd_build(args) -> int:
    from recap.encoders.gnn import GnnConfig, prepare_gnn_cache

    datasets, seeds = _datasets(args.datasets), parse_seeds(args.seeds)
    i, n = _parse_shard(args.shard)
    tasks = []
    for (_bb, cv, arch, nl, hid, ep) in GRID:
        if args.only and cv not in args.only.split(","):
            continue
        for ds in datasets:
            for sd in seeds:
                if not (GNN_CACHE_ROOT / cv / f"{ds}_seed{sd:03d}.npz").exists():
                    tasks.append((cv, arch, nl, hid, ep, ds, sd))
    mine = [t for k, t in enumerate(tasks) if k % n == i]
    print(f"[build {i}/{n}] {len(mine)} of {len(tasks)} missing tasks on {args.device}", flush=True)
    for (cv, arch, nl, hid, ep, ds, sd) in mine:
        if (GNN_CACHE_ROOT / cv / f"{ds}_seed{sd:03d}.npz").exists():
            continue
        prepare_gnn_cache(GnnConfig(
            dataset=ds, seed=sd, device=args.device, cache_version=cv, architecture=arch,
            n_layers=nl, hidden_dim=hid, epochs=ep, fit_on="train",
        ))
        print(f"[build {i}/{n}] {cv:12s} {ds:32s} seed{sd:03d} ep{ep} done", flush=True)
    print(f"[build {i}/{n}] DONE", flush=True)
    return 0


def cmd_score(args) -> int:
    datasets, seeds = _datasets(args.datasets), parse_seeds(args.seeds)
    i, n = _parse_shard(args.shard)
    tasks = []
    for (_bb, cv, *_rest) in GRID:
        for ds in datasets:
            for sd in seeds:
                if (GNN_CACHE_ROOT / cv / f"{ds}_seed{sd:03d}.npz").exists():
                    tasks.append((cv, ds, sd))
    mine = [t for k, t in enumerate(tasks) if k % n == i]
    print(f"[score {i}/{n}] {len(mine)} of {len(tasks)} scorable tasks", flush=True)
    done = 0
    for (cv, ds, sd) in mine:
        out = SHARD_DIR / cv / f"{ds}_seed{sd:03d}.csv"
        if out.exists():
            done += 1
            continue
        rows = score_valid(ds, sd, cv)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".csv.tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(out)
        done += 1
        if done % 20 == 0:
            print(f"[score {i}/{n}] {done}/{len(mine)}", flush=True)
    print(f"[score {i}/{n}] DONE ({done})", flush=True)
    return 0


def cmd_consolidate(args) -> int:
    shards = sorted(SHARD_DIR.glob("*/*.csv"))
    if not shards:
        print("no shards found", file=sys.stderr)
        return 1
    df = pd.concat([pd.read_csv(s) for s in shards], ignore_index=True)
    # The epoch-budget sweep is a single-seed design-sensitivity diagnostic (seed 1), matching the
    # ridge-penalty sweep. Keep only seed 1 so the committed CSV, figures, and text stay consistent
    # even if extra-seed shards happen to be present locally.
    df = df[df["seed"] == 1].reset_index(drop=True)
    out = RESULTS_ROOT / "tables" / "epoch_sweep.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}  ({len(df)} rows, {df.dataset.nunique()} datasets, "
          f"{sorted(df.epochs.unique())} epochs, backbones={sorted(df.backbone.unique())})")
    # mean over seeds then over endpoints, grouped by METRIC (not task) so AUROC / AUPRC / MAE /
    # Spearman -- different units -- are never averaged together.
    g = (df.groupby(["dataset", "metric", "backbone", "epochs", "variant"])["value"].mean()
         .reset_index())
    summ = (g.groupby(["metric", "backbone", "epochs", "variant"])["value"].mean().reset_index())
    n_ep = (df.groupby("metric")["dataset"].nunique())
    for metric in sorted(summ.metric.unique()):
        arrow = "lower=better" if metric == "mae" else "higher=better"
        print(f"\n=== {metric} ({arrow}, {n_ep[metric]} endpoints): mean valid metric ===")
        piv = (summ[summ.metric == metric]
               .pivot_table(index="epochs", columns=["backbone", "variant"], values="value")
               .round(4))
        print(piv.to_string())
    return 0


def cmd_smoke(args) -> int:
    """Score one (dataset,seed) with the lean scorer AND run_one; assert gnn_only/recap match."""
    from recap.experiments.primary import run_one

    ds, sd, cv = args.dataset, args.seed, args.cache_version
    lean = {r["variant"]: r["value"] for r in score_valid(ds, sd, cv)}
    full = run_one(ds, sd, cache_version=cv, blocks=("all",))
    ref = {r["variant"]: r["value"] for r in full
           if r["split"] == "valid" and r["variant"] in ("gnn_only", "recap")}
    print(f"smoke {ds} seed{sd:03d} cv={cv}")
    ok = True
    for v in ("gnn_only", "recap"):
        d = abs(lean[v] - ref[v])
        flag = "OK" if d < 1e-9 else "MISMATCH"
        ok = ok and d < 1e-9
        print(f"  {v:10s} lean={lean[v]:.10f} run_one={ref[v]:.10f} |d|={d:.2e} {flag}")
    print("SMOKE PASS" if ok else "SMOKE FAIL")
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--datasets", default="all")
    b.add_argument("--seeds", default="1:2")  # seed-1 design-sensitivity diagnostic
    b.add_argument("--device", default="cuda:0")
    b.add_argument("--shard", default="0/1")
    b.add_argument("--only", default=None, help="comma list of cache_versions to restrict to")
    b.set_defaults(func=cmd_build)

    s = sub.add_parser("score")
    s.add_argument("--datasets", default="all")
    s.add_argument("--seeds", default="1:2")  # seed-1 design-sensitivity diagnostic
    s.add_argument("--shard", default="0/1")
    s.set_defaults(func=cmd_score)

    c = sub.add_parser("consolidate")
    c.set_defaults(func=cmd_consolidate)

    k = sub.add_parser("smoke")
    k.add_argument("--dataset", default="caco2_wang")
    k.add_argument("--seed", type=int, default=0)
    k.add_argument("--cache-version", default="gcn")
    k.set_defaults(func=cmd_smoke)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
