"""Use a synthetic public release. No benchmark data are opened by these tests."""

import json
from pathlib import Path

import pytest

from autoformalism.benchmarks.audited_release import seal
from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.staged_topology import content_hash
from scripts import prepare_formal_validation as custody
from scripts.formal_evaluation import identity as ids
from tests.test_formal_evaluation import _study


def _fixture(tmp_path, monkeypatch, answer=5.0, same=False):
    root = tmp_path / "release"
    cell = root / "public/example"
    cell.mkdir(parents=True)
    (cell / "proposer_prompt.txt").write_text("An input u drives y through memory.")
    seal(
        cell / "specification.json",
        {
            "protocol": "phase-c-development-2",
            "benchmark_id": "example",
            "external_inputs": ["u"],
            "fixed_covariates": [],
            "auxiliaries": [],
            "targets": ["y"],
        },
    )
    train = {
        "time": [0.0, 1.0, 2.0],
        "trajectory_id": "train_000",
        "targets": {"y": [3.0, 4.0, 5.0]},
        "external_inputs": {"u": [0.0, 1.0, 1.0]},
        "auxiliaries": {},
        "fixed_covariates": {},
    }
    val = train | {"targets": {"y": [3.0, 4.0, answer]}}
    if not same:
        val["trajectory_id"] = "val_000"
    for name, record in [("train", train), ("val", val)]:
        seal(
            cell / f"{name}.json",
            {"name": name, "fingerprint": content_sha256([record]), "rows": [record]},
        )
    hashes = {f"public/example/{k}": ids.sha(cell / k) for k in custody.FILES}
    summary = {
        "status": "complete",
        "ready_for_development": True,
        "whole_phase_c_roster_ready": True,
        "expected_cells": 1,
        "ready_cells": 1,
        "test_generated": False,
        "cells": [{"cell": "example", "ready_for_development": True, "files": hashes}],
    }
    seal(root / "summary.json", summary)
    method, _ = _study()
    method["tasks"]["example"].update(
        document=ids.sha(cell / "proposer_prompt.txt"),
        training=content_hash(custody._convert(custody.load_public_cell(cell)[1])),
    )
    method.pop(ids.DIGEST)
    key = content_hash(method)
    method[ids.DIGEST] = key
    monkeypatch.setattr(custody.freeze, "load", lambda *_: method)
    return tmp_path / "method", key, root, content_sha256(summary), tmp_path / "out"


def test_validation_custody_resume_and_future_labels(tmp_path, monkeypatch):
    a = _fixture(tmp_path / "a", monkeypatch)
    open_file = Path.open

    def protect(path, *args, **kwargs):
        if path.is_relative_to(a[2]):
            assert path.name in (*custody.FILES, "summary.json")
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", protect)
    receipt = custody.prepare(*a)
    assert receipt["split"] == "val" and receipt["events"] == 1
    assert custody.prepare(*a) == receipt
    public = ids.read(a[-1] / "public/requests.json", receipt["request"])
    assert "val_000" not in json.dumps(public)
    b = _fixture(tmp_path / "b", monkeypatch, answer=1e7)
    other = custody.prepare(*b)
    assert receipt["request"] == other["request"]
    assert receipt["outcomes"] != other["outcomes"]


@pytest.mark.parametrize("change", ["wrong_release", "changed_file", "same_id", "link"])
def test_receipt_must_match_before_release(tmp_path, monkeypatch, change):
    args = list(_fixture(tmp_path, monkeypatch, same=change == "same_id"))
    path = args[2] / "public/example/val.json"
    if change == "wrong_release":
        args[3] = "0" * 64
    if change == "changed_file":
        path.write_text(path.read_text() + "\n")
    if change == "link":
        path.rename(path.with_suffix(".old"))
        path.symlink_to(path.with_suffix(".old"))
    with pytest.raises(ValueError):
        custody.prepare(*args)
    assert not (args[-1] / "commitments.json").exists()
    assert not (args[-1] / "public/requests.json").exists()
