#!/usr/bin/env python
"""Mechanism analysis on the trainval (headline) protocol.

Produces two tables, both on the SAME fixed-GCN + train+valid-refit path as the
main results (verified to reproduce trainval.csv bit-for-bit via build_trainval_preds):

  results/tables/mechanism_controls.csv   -- GRiC vs residual-target controls
        (target_centered, self_h, permuted) on the test primary metric. Isolates *why* the
        OOF-residual target works: re-predicting the centered label (double-counting),
        correcting from the GNN's own embedding (no complementary signal), or shuffling the
        residual (no per-molecule alignment) should each forfeit the gain.

  results/tables/instancewise_decomp.csv  -- per-molecule rescue/retain counts for GRiC and
        the first-order combiners on the (GNN, manual) base-correctness disagreement cells.
        rescue = beats the worse base when GNN is wrong but manual is right; retain = beats it
        when GNN is right but manual is wrong. An oracle selector scores 1.0 in both.

CPU only (reuses the precomputed gcn / gcn_tv npz caches; no GPU). Resumable: existing
(dataset, seed) rows in mechanism_controls.csv are skipped.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from recap.data.datasets import ADMET_DATASETS, parse_datasets, parse_seeds  # noqa: E402
from recap.experiments.mechanism import mechanism_one  # noqa: E402
from recap.paths import RESULTS_ROOT  # noqa: E402

OUT_CTRL = RESULTS_ROOT / "tables" / "mechanism_controls.csv"
OUT_DECOMP = RESULTS_ROOT / "tables" / "instancewise_decomp.csv"
SEEDS = [1, 2, 3, 4, 5]


def _task(args):
    ds, seed = args
    ctrl, dec = mechanism_one(ds, seed)
    return ds, seed, ctrl, dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(ADMET_DATASETS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--jobs", type=int, default=8, help="parallel worker processes (CPU)")
    args = ap.parse_args()
    failed = False
    OUT_CTRL.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if OUT_CTRL.exists():
        done = {(r.dataset, int(r.seed)) for r in pd.read_csv(OUT_CTRL).itertuples()}
    pending = [(ds, s) for ds in parse_datasets(args.datasets)
               for s in parse_seeds(args.seeds) if (ds, s) not in done]
    if not pending:
        print("nothing to do (all (dataset, seed) present)")
        return 0
    print(f"running {len(pending)} (dataset, seed) tasks on {args.jobs} workers", flush=True)

    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for fut in as_completed([ex.submit(_task, p) for p in pending]):
            try:
                ds, seed, ctrl, dec = fut.result()
            except Exception as e:  # noqa: BLE001
                failed = True
                print(f"FAIL: {type(e).__name__}: {e}", flush=True)
                continue
            pd.DataFrame([ctrl]).to_csv(OUT_CTRL, mode="a", header=not OUT_CTRL.exists(), index=False)
            pd.DataFrame(dec).to_csv(OUT_DECOMP, mode="a", header=not OUT_DECOMP.exists(), index=False)
            d = ctrl["recap"] - max(ctrl["target_centered"], ctrl["self_h"], ctrl["permuted"])
            print(f"{ds} seed{seed}: recap={ctrl['recap']:.3f} "
                  f"(tc={ctrl['target_centered']:.3f} sh={ctrl['self_h']:.3f} "
                  f"pm={ctrl['permuted']:.3f}; recap-best_ctrl={d:+.3f})", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
