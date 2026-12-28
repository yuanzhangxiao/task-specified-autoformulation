"""A client receives one fitted parent and no scientific answers or siblings."""

import json

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback import portable
from tests.test_verification_feedback_revise import setup


def test_portable_request_omits_labels_and_other_trials(tmp_path):
    _, path, _ = setup(tmp_path)
    obj = json.loads(path.read_bytes())
    trial = obj["trials"]["alpha"]
    p = {
        "selection": "leader",
        "token": obj["packet"],
        "reading": obj["reading"],
        "fits": {"leader": trial | {"grade": "x"}, "second": {}},
        "panel": "example",
        "jobs": {"leader": ["primary"]},
    }
    assert portable.request(p) == obj | {"limits": [], "trials": {"candidate": trial}}


def test_staging_is_resumable_and_detects_changes(tmp_path):
    path = tmp_path / "a" / "b"
    with pytest.raises(ValueError, match="Missing"):
        portable.store(path, b"alpha", verify=True)
    portable.store(path, b"alpha")
    portable.store(path, b"alpha", verify=True)
    with pytest.raises(ValueError, match="Modified"):
        portable.store(path, b"beta")


def test_comparison_keeps_failed_starts_and_rejects_different_math(tmp_path):
    row = {
        "option": {"start": 0},
        "assessment": None,
        "result": {"issues": ["failed"]},
        "diagnostic": {"calls": 2},
        "change": None,
    }
    old = {}
    for i in range(2):
        old[str(i)] = row | {"receipt": "old"}
        ids.write(
            tmp_path / f"round-{i}.json",
            {"records": {str(i): row | {"receipt": "new"}}},
        )
    portable.compare_slots(tmp_path, old, 2)
    with pytest.raises(ValueError, match="Different standalone budget"):
        portable.compare_slots(tmp_path, old, 1)
    old["1"]["result"] = {"issues": []}
    with pytest.raises(ValueError, match="Different standalone result"):
        portable.compare_slots(tmp_path, old, 2)
