"""Smoke the study entry point without access to the experiment's external inputs."""

import subprocess
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts/mechanism_integration/reproduce.sh"
)


def call(tmp_path, *args):
    return subprocess.run(
        ["bash", str(SCRIPT), *args], cwd=tmp_path, text=True, capture_output=True
    )


def test_study_usage_needs_no_data(tmp_path):
    result = call(tmp_path, "--help")
    assert result.returncode == 0
    assert "OUTPUT_NAME" in result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "args", [[], [".."], ["target/folder"], ["case", "0"], ["case", "-5"], ["--remove"]]
)
def test_invalid_replay_arguments_do_not_create_receipts(tmp_path, args):
    result = call(tmp_path, *args)
    assert result.returncode == 2 and "Usage" in result.stderr
    assert not list(tmp_path.iterdir())


def test_missing_inputs_fail_before_staging(tmp_path):
    result = call(tmp_path, "attempt", "3")
    assert result.returncode == 2 and "Missing" in result.stderr
    assert not list(tmp_path.iterdir())
