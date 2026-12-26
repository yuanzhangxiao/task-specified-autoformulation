"""Formal assessment across independently prepared input files."""

from copy import deepcopy

import pytest

from autoformalism.benchmarks.audited_release import seal
from autoformalism.fitting.public_fitting import content_sha256
from scripts.efficient_assessment import transfer
from scripts.formal_evaluation.identity import sha
from tests.test_rivals_grammar import examples, problem
from tests.test_rivals_routes import data


def test_cycle_is_reported_separately_from_a_forecast_failure():
    t = problem(
        ["x"],
        ["u", "v"],
        [
            {"kind": "memory", "source": "x", "target": "u"},
            {"kind": "path", "source": "v", "target": "u"},
            {"kind": "path", "source": "u", "target": "v"},
        ],
    )
    rows = data(t)
    status = transfer.describe([transfer.freeze(t, rows, j) for j in range(2)], rows)
    assert (
        status["status"] == "unsupported_cyclic_paths" and status["probability"] is None
    )


def test_verified_public_inputs_and_rejection_of_extra_files(tmp_path):
    task = next(examples())
    r = data(task)
    rows = deepcopy(r)
    for entry in rows:
        entry["external_inputs"] = entry.pop("inputs")
        entry["fixed_covariates"] = entry.pop("covariates")
    root = tmp_path / "opaque"
    root.mkdir()
    (root / "proposer_prompt.txt").write_text("public")
    seal(
        root / "train.json",
        {"rows": rows, "name": "train", "fingerprint": content_sha256(rows)},
    )
    seal(root / "task.json", task.model_dump(mode="json"))
    seal(root / "observation.json", {"percent": 0, "post_start_errors": "none"})
    files = {p.name: sha(p) for p in root.iterdir()}
    t, paired = transfer.packet(tmp_path, "opaque", files)
    got = transfer.describe([transfer.freeze(t, paired, j) for j in range(2)], paired)
    assert got["status"] == "selected" and got["probability"] is None
    (root / "leak.json").write_text("forbidden")
    with pytest.raises(ValueError, match="Unexpected"):
        transfer.packet(tmp_path, "opaque", files)
    with pytest.raises(ValueError):
        transfer.adapt(rows * 2)
