"""Summarize TDC labels by endpoint, seed and split on the original assay scale."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import load_labels, load_split, metric_and_task
from recap.paths import RESULTS_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=parse_datasets, default="all")
    parser.add_argument("--seeds", type=parse_seeds, default="1:6")
    parser.add_argument("--out", type=Path, default=RESULTS_ROOT / "revision" / "split_labels.csv")
    args = parser.parse_args()
    rows = []
    for dataset in args.datasets:
        _, task = metric_and_task(dataset)
        for seed in args.seeds:
            manifest = load_split(dataset, seed)
            labels = load_labels(dataset, manifest)
            for split in ("train", "valid", "test"):
                y = labels[manifest["split"].to_numpy() == split]
                row = dict(dataset=dataset, seed=seed, split=split, task=task, n=len(y))
                if task == "classification":
                    row.update(positive=int((y == 1).sum()), negative=int((y == 0).sum()),
                               positive_fraction=y.mean())
                else:
                    quantiles = np.quantile(y, [0, .05, .25, .5, .75, .95, 1])
                    row.update(zip(("min", "q05", "q25", "median", "q75", "q95", "max"), quantiles))
                    row.update(mean=y.mean(), sd=y.std(ddof=1),
                               skewness=skew(y.astype(float), bias=False),
                               excess_kurtosis=kurtosis(y.astype(float), fisher=True, bias=False))
                rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
