"""The control changes spellings and folder names before an independent fit."""

from copy import deepcopy

import pytest

from scripts.formal_tasks import example, invariance, positions, prepare
from scripts.graph_release import release


def test_rebind_uses_only_training_and_public_meaning(tmp_path):
    src, study, other = [tmp_path / k for k in ("example", "study", "control")]
    example.write(src)
    args = src / "inputs", src / "example.json"
    prepare.prepare(tmp_path / "plain", *args)
    with pytest.raises(ValueError, match="positional"):
        invariance.prepare(tmp_path / "plain", other)
    positions.build(study, *args)
    result = invariance.prepare(study, other)
    assert invariance.prepare(study, other) == result
    [(key, task)] = result["pairs"].items()
    assert key != task["original"]
    assert release.packet(other / "compiled" / key) == release.packet(
        study / "compiled" / task["original"]
    )
    (other / "compiled" / "unexpected").mkdir()
    with pytest.raises(ValueError, match="Unexpected control"):
        invariance.prepare(study, other)


def test_control_distinguishes_decision_schedule_and_prediction():
    item = {
        "public": "key",
        "construction": "c",
        "decision": "d",
        "scores": 0.02,
        "receipts": "e",
        "schedules": ["t1", "t2"],
        "curves": ["p", "q"],
    }
    pairs = {"hidden": {"original": "first", "public": "key"}}
    a, b = {"first": item}, {"hidden": deepcopy(item)}
    check = invariance.differences(a, b, pairs)
    assert check["matching"] == check["events"] == 2
    assert check["construction"] == check["decision"] == 1
    b["hidden"].update(curves=["p", "r"], decision="other")
    check = invariance.differences(a, b, pairs)
    assert check["matching"] == 1 and check["decision"] == 0
    with pytest.raises(ValueError, match="Non-bijective"):
        invariance.differences(a, b, {})
    b["hidden"]["schedules"].reverse()
    with pytest.raises(ValueError, match="schedules"):
        invariance.differences(a, b, pairs)
