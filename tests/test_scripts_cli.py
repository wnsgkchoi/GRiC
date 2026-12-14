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
    "reproduce_tab6_backbones_and_fhgnn.py",
    "reproduce_tab7_fig7_external_chemberta.py",
    "reproduce_fig8_oof_ablation_and_solver.py",
    "reproduce_fig9_fig10_boundaries_leaderboard.py",
    "reproduce_canonical_gcn.py",
    "reproduce_official_fusion_22.py",
    "reproduce_val_selection_exact50.py",
    "reproduce_is_ablations_and_hpo.py",
)


def test_scripts_directory_contains_only_clean_snake_case_files() -> None:
    py_files = sorted(p.name for p in SCRIPTS_DIR.glob("*.py"))
    expected = sorted(["_experiment_shards.py", "_external_datasets.py", *PUBLIC_CLI_SCRIPTS])
    assert py_files == expected
    for name in py_files:
        assert not name.startswith("Revision_"), f"Legacy Revision_ prefix found: {name}"


def test_public_scripts_are_standalone_result_only() -> None:
    forbidden_tokens = (
        "/data2/" + "choi0425",
        "writing_" + "progress/",
        "Revision" + "/",
        "matplot" + "lib",
        "py" + "plot",
        "save" + "fig",
        "\\begin{" + "table}",
        "ADMET" + "-AI",
        "admet_" + "ai",
        "moleculenet-" + "budgets",
    )
    allowed_expansionrx_manifest_key = "Revision/" + "phase_1/anchor_label_budget_20261119/"
    for py_path in sorted(SCRIPTS_DIR.glob("*.py")):
        lines = py_path.read_text(encoding="utf-8").splitlines()
        for lineno, line in enumerate(lines, 1):
            for token in forbidden_tokens:
                if (
                    token == "Revision" + "/"
                    and py_path.name == "reproduce_tabS18_expansionrx.py"
                    and allowed_expansionrx_manifest_key in line
                ):
                    continue
                assert token not in line, f"Forbidden token {token!r} found in {py_path.name}:{lineno}"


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
