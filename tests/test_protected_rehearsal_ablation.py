"""Isolate the extra shape constraints from all prior safeguards."""

from copy import deepcopy

import pytest

from scripts.protected_rehearsal import ablation, audit, comparison, run
from tests.test_protected_rehearsal_audit import solved


def test_control_only_hides_shape_checks_and_recovers_them_afterwards(
    tmp_path, monkeypatch
):
    for arm in ("a", "b"):
        (tmp_path / arm).mkdir()
    args = solved(tmp_path / "a", monkeypatch, "direct")
    primary, _, _, study, _, _, proof = args
    blind = ablation.Control(**vars(study))
    outcome = run.select(blind, proof, tmp_path / "b", "control")
    assert outcome["effort"] == primary["effort"]
    for key in run.STAGES:
        before = primary["stages"][key]["review"]["report"]
        assert before["shapes"]
        assert outcome["stages"][key]["review"]["report"] == before | {"shapes": []}
    actual = ablation.measure(study, blind, proof, outcome)
    assert actual["report"] == primary["stages"]["final"]["review"]["report"]
    row = audit.assess(*args)
    measured = comparison.paired({"a": row}, {"a": actual})
    assert measured["changed"] == 0
    assert measured["protected"] == measured["control"]
    assert measured["control"]["lost"] == 0
    bad = actual | {"parent": {}}
    with pytest.raises(ValueError, match="starting"):
        comparison.paired({"a": row}, {"a": bad})
    with pytest.raises(ValueError, match="Missing"):
        comparison.paired({"a": row}, {})
    corrupt = deepcopy(outcome)
    corrupt["stages"]["final"]["review"]["report"]["nmse"] += 0.01
    with pytest.raises(ValueError, match="Changed prediction"):
        ablation.measure(study, blind, proof, corrupt)


def test_control_skips_unavailable_interface_and_invalid_count(tmp_path):
    unsupported = {"status": "unchanged", "reason": "missing"}
    assert ablation.measure(None, None, None, unsupported) == unsupported
    with pytest.raises(ValueError, match="positive"):
        ablation.compare(tmp_path, tmp_path, 0)
