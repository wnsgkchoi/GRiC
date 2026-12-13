"""CLI smoke tests verifying every public script in ``scripts/`` and ``reproduce/``."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"

PUBLIC_CLI_SCRIPTS: tuple[str, ...] = (
    "prepare_tdc_data.py",
    "train_gnn_cache.py",
    "reproduce_tab2_primary_benchmark.py",
    "reproduce_tab3_matched_and_penalties.py",
    "reproduce_fig4_fig5_fwl_and_size.py",
    "reproduce_tab4_direction_and_features.py",
    "reproduce_fig6_tabS5_unseen_calibration.py",
    "reproduce_tabS18_expansionrx.py",
    "reproduce_tab5_admetai.py",
    "reproduce_tab6_backbones_and_fhgnn.py",
    "reproduce_tab7_fig7_external_chemberta.py",
    "reproduce_fig8_oof_ablation_and_solver.py",
    "reproduce_fig9_fig10_boundaries_leaderboard.py",
    "reproduce_tab9_regime_diagnostics.py",
)


def test_scripts_directory_contains_only_clean_snake_case_files() -> None:
    py_files = sorted(p.name for p in SCRIPTS_DIR.glob("*.py"))
    expected = sorted(["_experiment_shards.py", "_external_datasets.py", *PUBLIC_CLI_SCRIPTS])
    assert py_files == expected
    for name in py_files:
        assert not name.startswith("Revision_"), f"Legacy Revision_ prefix found: {name}"


@pytest.mark.parametrize("script_name", PUBLIC_CLI_SCRIPTS)
def test_public_script_help_exits_cleanly(script_name: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script_name), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{script_name} --help failed:\n{proc.stderr}"
    assert "usage:" in proc.stdout.lower()


def test_reproduce_runner_help_and_expansionrx_selftest(tmp_path: Path) -> None:
    proc_help = subprocess.run(
        [sys.executable, str(REPO_ROOT / "reproduce" / "run.py"), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_help.returncode == 0
    proc_self = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "reproduce" / "run.py"),
            "fit",
            "expansionrx",
            "--output",
            str(tmp_path / "selftest"),
            "self-test",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_self.returncode == 0, proc_self.stderr
    assert "Readout reference check passed" in proc_self.stdout
