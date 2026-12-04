#!/usr/bin/env python3
"""Unified CLI entry point for staging and replaying frozen revision prediction bundles."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from replay import COUNTS, ENGINES, SCORE
from snapshot import EXPANSION, PHASE, STAGE, read_json

LEGACY_ENGINE_KEYS: dict[str, str] = {
    "reproduce/engines/run_uncertainty.py": "Revision/phase_1/run_uncertainty.py",
    "reproduce/engines/grover_reporting.py": "Revision/phase_1/research_oof12h_20261115_0720/scripts/reporting.py",
    "reproduce/engines/e1_reporting.py": "Revision/phase_1/research_final12h_20261111_2024/scripts/reporting.py",
    "reproduce/engines/expansionrx_run.py": "Revision/phase_1/anchor_label_budget_20261119/run.py",
    "reproduce/engines/expansionrx_score.py": "Revision/phase_1/anchor_label_budget_20261119/score.py",
}


def sha256_digest(path: Path) -> str:
    """Compute SHA-256 hex digest of ``path``."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_bundle_counts(study: str, folder: Path) -> None:
    """Verify expected .npz cell counts per block inside ``folder``."""
    for block, count in COUNTS[study].items():
        actual = len(list((folder / block).glob("*.npz")))
        if actual != count:
            raise ValueError(f"{study}/{block}: expected {count} cells, found {actual}")


def build_manifest(study: str, folder: Path) -> dict[str, object]:
    """Build SHA-256 manifest of frozen input files and vendored scoring engines."""
    verify_bundle_counts(study, folder)
    manifest = folder / "manifest.json"
    src_map: dict[str, str] = {}
    for engine_path in ENGINES[study]:
        rel = engine_path.relative_to(ROOT).as_posix()
        src_map[LEGACY_ENGINE_KEYS.get(rel, rel)] = sha256_digest(engine_path)
    return {
        "schema": 1,
        "study": study,
        "cells": COUNTS[study],
        "files": {
            p.relative_to(folder).as_posix(): sha256_digest(p)
            for p in sorted(folder.rglob("*"))
            if p.is_file() and p != manifest
        },
        "scoring_sources": src_map,
    }


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    """Parse CLI subcommands and pass-through trainer options."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("snapshot", "Stage retained prediction bundles for portable replay"),
        ("score", "Regenerate analysis CSVs from a verified frozen snapshot"),
    ):
        sub = subparsers.add_parser(command, help=help_text)
        sub.add_argument("study", choices=[*SCORE, "all"])
        if command == "score":
            sub.add_argument("--input", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)

    fit = subparsers.add_parser("fit", help="Forward options to the standalone study trainer")
    fit.add_argument("study", choices=["tdc", "expansionrx"])
    fit.add_argument("--output", type=Path, required=True)
    args, options = parser.parse_known_args()
    if options and args.command != "fit":
        parser.error(f"Unexpected options: {' '.join(options)}")
    return args, options


def main() -> None:
    """Execute snapshot, score, or fit command."""
    args, options = parse_args()
    if args.command == "fit":
        if args.study == "expansionrx":
            runner = (
                EXPANSION / "run.py"
                if (EXPANSION / "run.py").exists()
                else (ROOT / "scripts" / "reproduce_tabS18_expansionrx.py")
            )
            cmd = [sys.executable, str(runner), *options, "--output", str(args.output.resolve())]
        else:
            if (PHASE / "run_fresh_matched.py").exists():
                runner = PHASE / "run_fresh_matched.py"
                cmd = [sys.executable, str(runner), *options, "--output-dir", str(args.output.resolve())]
            else:
                runner = ROOT / "scripts" / "reproduce_tab3_matched_and_penalties.py"
                cmd = [
                    sys.executable,
                    str(runner),
                    "fit-matched",
                    *options,
                    "--out",
                    str(args.output.resolve()),
                ]
        subprocess.run(cmd, cwd=ROOT, check=True)
        return

    studies = list(SCORE) if args.study == "all" else [args.study]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for study in studies:
        dest = output / study
        if args.command == "snapshot":
            dest.mkdir()
            STAGE[study](dest)
            manifest = build_manifest(study, dest)
            (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        else:
            source = args.input.resolve() / study
            if build_manifest(study, source) != read_json(source / "manifest.json"):
                raise ValueError(f"{study} snapshot or scoring code does not match manifest.json")
            dest.mkdir()
            SCORE[study](source, dest)
        print(f"{study}: {dest}", flush=True)


if __name__ == "__main__":
    main()
