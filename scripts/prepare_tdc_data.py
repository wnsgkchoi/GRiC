#!/usr/bin/env python3
"""Download the TDC ADMET benchmark, build scaffold splits, and cache RDKit features.

Manuscript coverage:
    - Supplementary Table S1 & Additional file 2: Split molecule counts, binary class
      prevalences, and regression target distribution moments (via ``--write-distributions``).
    - Supplementary Table S2: 2,738-column five-family RDKit descriptor bank
      (ECFP4, MACCS, Avalon, ErG, RDKit 2D).

Example:
    python scripts/prepare_tdc_data.py --datasets all --seeds 1:6 --write-distributions
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

from filelock import FileLock
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recap.data.datasets import ADMET_DATASETS, parse_datasets, parse_seeds
from recap.data.loaders import load_labels, load_split, metric_and_task
from recap.data.splits import prepare_splits
from recap.features.build import prepare_features
from recap.paths import RESULTS_ROOT, TDC_ROOT

TDC_DATAVERSE_URL = "https://dataverse.harvard.edu/api/access/datafile/4426004?format=original"
TDC_ARCHIVE_SHA256 = "bd0005246cb6f1672333c28ad202112a8bf071ab65d847848715030308faf1f1"


def install_tdc_archive(local_archive: Path | None = None) -> None:
    """Download or verify the 22-endpoint TDC ADMET benchmark archive."""
    TDC_ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(TDC_ROOT / ".admet_group.lock")):
        destination = TDC_ROOT / "admet_group"
        if destination.is_dir():
            return
        if local_archive is None:
            request = Request(TDC_DATAVERSE_URL, headers={"User-Agent": "GRiC/1.1"})
            with urlopen(request, timeout=90) as response:
                payload = response.read()
        else:
            payload = local_archive.read_bytes()

        digest = hashlib.sha256(payload).hexdigest()
        if digest != TDC_ARCHIVE_SHA256:
            raise ValueError(
                f"SHA-256 mismatch for TDC ADMET archive (expected {TDC_ARCHIVE_SHA256}, got {digest})."
            )

        with TemporaryDirectory(dir=TDC_ROOT) as tmp_dir, ZipFile(io.BytesIO(payload)) as archive:
            for endpoint in ADMET_DATASETS:
                for filename in ("train_val.csv", "test.csv"):
                    archive.extract(f"admet_group/{endpoint}/{filename}", tmp_dir)
            (Path(tmp_dir) / "admet_group").rename(destination)


def write_split_distributions(
    datasets: list[str],
    seeds: list[int],
    output_path: Path,
) -> Path:
    """Summarize per-split molecule counts, class prevalences, and regression moments."""
    rows: list[dict[str, object]] = []
    for dataset in datasets:
        _, task = metric_and_task(dataset)
        for seed in seeds:
            manifest = load_split(dataset, seed)
            labels = load_labels(dataset, manifest)
            for split_name in ("train", "valid", "test"):
                y = labels[manifest["split"].to_numpy() == split_name]
                record: dict[str, object] = {
                    "dataset": dataset,
                    "seed": seed,
                    "split": split_name,
                    "task": task,
                    "n": int(len(y)),
                }
                if task == "classification":
                    record.update(
                        positive=int((y == 1).sum()),
                        negative=int((y == 0).sum()),
                        positive_fraction=float(y.mean()),
                    )
                else:
                    quantiles = np.quantile(y, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
                    record.update(
                        dict(zip(("min", "q05", "q25", "median", "q75", "q95", "max"), quantiles))
                    )
                    yf = y.astype(np.float64)
                    record.update(
                        mean=float(yf.mean()),
                        sd=float(yf.std(ddof=1)),
                        skewness=float(skew(yf, bias=False)),
                        excess_kurtosis=float(kurtosis(yf, fisher=True, bias=False)),
                    )
                rows.append(record)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--datasets",
        type=parse_datasets,
        default="all",
        help="Either 'all' or a comma-separated list of TDC ADMET endpoint names.",
    )
    parser.add_argument(
        "--seeds",
        type=parse_seeds,
        default="1:6",
        help="Comma-separated seed IDs or half-open interval START:STOP (default '1:6').",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel processes for RDKit descriptor extraction.",
    )
    parser.add_argument(
        "--tdc-archive",
        type=Path,
        default=None,
        help="Optional path to a pre-downloaded copy of Harvard Dataverse file 4426004.",
    )
    parser.add_argument(
        "--write-distributions",
        action="store_true",
        help="Also write Table S1 / Additional file 2 split distribution CSV.",
    )
    parser.add_argument(
        "--distributions-out",
        type=Path,
        default=RESULTS_ROOT / "tables" / "tdc_split_distributions.csv",
        help="Output CSV path when --write-distributions is set.",
    )
    return parser.parse_args()


def main() -> int:
    """Entry point for TDC data, split, and feature preparation."""
    args = parse_args()
    install_tdc_archive(args.tdc_archive)
    prepare_splits(args.datasets, args.seeds)
    prepare_features(args.datasets, workers=args.workers)
    if args.write_distributions:
        out_file = write_split_distributions(args.datasets, args.seeds, args.distributions_out)
        print(f"Wrote split distributions: {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
