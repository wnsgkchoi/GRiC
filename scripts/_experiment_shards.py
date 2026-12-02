"""Write one result CSV per endpoint and seed, with a shared experiment specification."""

import json
import os
import tempfile
from pathlib import Path

import pandas as pd


def _check_settings(directory, settings):
    metadata = directory / "settings.json"
    if not metadata.exists():
        if any(directory.glob("*.csv")) and not metadata.exists():
            raise ValueError(f"{directory} contains unlabelled result shards; choose another --out-name")
        # A second worker may start the same experiment before its first shard exists.
        with tempfile.TemporaryDirectory(dir=directory) as work:
            temp = Path(work) / "settings.json"
            temp.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
            try:
                os.link(temp, metadata)
            except FileExistsError:
                pass
    if json.loads(metadata.read_text()) != settings:
        raise ValueError(f"Experiment settings differ from {metadata}; choose another --out-name")


def run_shards(directory: Path, datasets, seeds, settings, run):
    directory.mkdir(parents=True, exist_ok=True)
    _check_settings(directory, settings)
    for dataset in datasets:
        for seed in seeds:
            target = directory / f"{dataset}_seed{seed:03d}.csv"
            if target.exists():
                print(f"Reusing {target}", flush=True)
                continue
            frame = pd.DataFrame(run(dataset, seed))
            with tempfile.TemporaryDirectory(dir=directory) as work:
                temp = Path(work) / target.name
                frame.to_csv(temp, index=False)
                temp.replace(target)
            print(f"Wrote {target}", flush=True)
