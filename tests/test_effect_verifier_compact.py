"""The compact wrapper leaves the adapter, worker, model and request bodies intact."""

import subprocess

import pytest

from scripts.effect_verifier import compact, reader
from tests.test_effect_verifier_language import NAMES, TEXT


def test_compact_stage_and_detect_changed_assets(tmp_path):
    reader.stage(
        tmp_path,
        [
            {
                "arm": "main",
                "line": "L2",
                "key": "x",
                "aliases": NAMES,
                "statement": TEXT,
            }
        ],
    )
    root = tmp_path / "jobs/q1"
    script = compact.script(root)
    subprocess.run(["bash", "-n"], check=True, text=True, input=script)
    assert (
        "SLURM_SUBMIT_DIR" in script
        and "../q1/worker.py" in script
        and TEXT not in script
    )
    (root / "provider.py").write_text("x")
    with pytest.raises(ValueError):
        compact.script(root)
