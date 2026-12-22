"""Isolate the extra shape constraints from all prior safeguards."""

from copy import deepcopy

import pytest

from scripts.protected_rehearsal import ablation, run
from tests.test_protected_rehearsal_audit import solved


def test_control_only_hides_shape_checks_and_recovers_them_afterwards(
    tmp_path, monkeypatch
):
    for arm in ("a", "b"):
        (tmp_path / arm).mkdir()
    primary, _, _, study, _, _, proof = solved(tmp_path / "a", monkeypatch, "direct")
    blind = ablation.Control(**vars(study))
    outcome = run.select(blind, proof, tmp_path / "b", "control")
    assert outcome["effort"] == primary["effort"]
    for key in run.STAGES:
        before = primary["stages"][key]["review"]["report"]
        assert before["shapes"]
        assert outcome["stages"][key]["review"]["report"] == before | {"shapes": []}
    actual = ablation.measure(study, blind, proof, outcome)
    assert actual["report"] == primary["stages"]["final"]["review"]["report"]
    corrupt = deepcopy(outcome)
    corrupt["stages"]["final"]["review"]["report"]["nmse"] += 0.01
    with pytest.raises(ValueError, match="Changed prediction"):
        ablation.measure(study, blind, proof, corrupt)


def test_control_skips_unavailable_interface_and_invalid_count(tmp_path):
    unsupported = {"status": "unchanged", "reason": "missing"}
    assert ablation.measure(None, None, None, unsupported) == unsupported
    with pytest.raises(ValueError, match="positive"):
        ablation.compare(tmp_path, tmp_path, 0)
