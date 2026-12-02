"""Download the TDC benchmark, create seeded split manifests and cache molecular features."""

import argparse
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

from filelock import FileLock

from recap.data.datasets import ADMET_DATASETS, parse_datasets, parse_seeds
from recap.data.splits import prepare_splits
from recap.features.build import prepare_features
from recap.paths import TDC_ROOT


def prepare_benchmark(archive):
    """Install the original 22-endpoint benchmark as one verified directory."""
    TDC_ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(TDC_ROOT / ".admet_group.lock"):
        destination = TDC_ROOT / "admet_group"
        if destination.is_dir():
            return
        if archive is None:
            request = Request("https://dataverse.harvard.edu/api/access/datafile/4426004?format=original",
                              headers={"User-Agent": "GRiC"})
            with urlopen(request, timeout=90) as response:
                data = response.read()
        else:
            data = archive.read_bytes()
        if hashlib.sha256(data).hexdigest() != "bd0005246cb6f1672333c28ad202112a8bf071ab65d847848715030308faf1f1":
            raise ValueError("Input does not match the TDC ADMET benchmark archive (Dataverse file 4426004)")
        with TemporaryDirectory(dir=TDC_ROOT) as temporary, ZipFile(io.BytesIO(data)) as bundle:
            for endpoint in ADMET_DATASETS:
                for name in ("train_val.csv", "test.csv"):
                    bundle.extract(f"admet_group/{endpoint}/{name}", temporary)
            (Path(temporary) / "admet_group").rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=parse_datasets, default="all", help="all or comma-separated endpoints")
    parser.add_argument("--seeds", type=parse_seeds, default="1:6", help="integers or start:stop (exclusive)")
    parser.add_argument("--workers", type=int, default=1, help="parallel feature-building processes")
    parser.add_argument("--tdc-archive", type=Path, help="use a local copy of Dataverse file 4426004")
    args = parser.parse_args()
    prepare_benchmark(args.tdc_archive)
    prepare_splits(args.datasets, args.seeds)
    prepare_features(args.datasets, workers=args.workers)


if __name__ == "__main__":
    main()
