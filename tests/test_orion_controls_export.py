"""Exercise the controls' independent accounting and fail-closed export checks."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.orion_controls import PROTOCOL, export, fit


def _slot(i, calls):
    return fit.narrow(
        {
            "tag": f"refit0-slot{i}",
            "calls": calls,
            "audits": int(calls > 0),
            "integrations": 2 * int(calls > 0),
            "derivative_replays": calls // 2,
            "status": "done" if calls else "duplicate",
        }
    )


def _example():
    model = {"point": [1.0], "terms": []}
    prefix = {
        "grid": {"fine": 4},
        "slots": [_slot(1, 23), _slot(2, 0)],
        "stages": {"parent": {"id": "parent", "model": model}},
    }
    joint = {
        "choice": "other",
        "route": None,
        "target": None,
        "model": model | {"point": [0.75]},
        "parts": 4,
    }
    original = {fit.SEAL: "prior", "prefix": prefix, "result": {"rule": joint}}
    task = {
        fit.SEAL: "later",
        "result": {
            "eligible": True,
            "details": {},
            "reason": "complete",
            "status": "refitted",
            "slots": list(prefix["slots"]),
            "rule": joint | {"choice": "fresh-slot"},
        },
    }
    return original, task


def test_work_counts_and_equation_identity():
    before, after = _example()
    counts = export._effort("refit", after, before)
    assert counts["slots"] == 2 and counts["attempts"] == 1
    assert counts["nfev"] == counts["calls"] == 23
    assert counts["integrations"] == 2 and counts["derivative_replays"] == 11
    assert counts["audits"] == 1
    assert counts["changed"] and not counts["changed_vs_primary"]
    assert counts["by_stage"]["refit"]["slots"] == 2
    assert counts["by_stage"]["expand"]["slots"] == 0
    after["result"]["slots"].pop()
    with pytest.raises(ValueError, match="opportunities"):
        export._effort("refit", after, before)


def test_incremental_work_is_relative_to_primary():
    before, after = _example()
    after["result"]["slots"] = [_slot(1, 1) | {"mode": "term"}]
    work = export._effort("extra", after, before)
    assert work["changed_vs_parent"] and not work["changed"]
    assert work["by_stage"]["term"]["calls"] == work["calls"] == 1
    with pytest.raises(ValueError, match="Unclassified"):
        export._stages("extra", [{"mode": "unknown"}])
    after["result"]["rule"] = None
    with pytest.raises(ValueError, match="availability"):
        export._effort("extra", after, before)


def test_refuse_missing_or_misbound_decisions(tmp_path):
    plan = {"training_only": True, "rules": PROTOCOL, "arm": "extra"}
    registration = sealed_write(tmp_path / "protocol.json", plan)
    index = {"plan": "pin", "protocol": registration[fit.SEAL], "tasks": {"q": "hash"}}
    confirmed = sealed_write(tmp_path / "decisions.json", index)
    check = export._inputs
    assert check(tmp_path, "pin", "extra", {"q": {}}) == confirmed
    for pin, arm, keys in [
        ("different", "extra", ["q"]),
        ("pin", "refit", ["q"]),
        ("pin", "extra", ["q", "r"]),
    ]:
        with pytest.raises(ValueError, match="unregistered"):
            check(tmp_path, pin, arm, dict.fromkeys(keys))


def test_changed_primary_schedule_digest_and_fallback_rejected(tmp_path):
    record = {"design": "a", "predicted": {"x": [2, 1]}, "fallback": False}
    for branch, fallback in [("a", False), ("b", True)]:
        val = record | {"fallback": fallback}
        sealed_write(tmp_path / "issued" / branch / "event-0.json", {"value": val})
        meta = {"events": 1, "digest": content_hash([val])}
        if not fallback:
            assert export._previous(tmp_path, branch, meta, [record]) == [
                record["predicted"]
            ]
        else:
            with pytest.raises(ValueError, match="fallback"):
                export._previous(tmp_path, branch, meta, [record])
        with pytest.raises(ValueError, match="schedule"):
            export._previous(tmp_path, branch, meta, [{"design": "changed"}])
        with pytest.raises(ValueError, match="predictions"):
            export._previous(tmp_path, branch, meta | {"digest": "other"}, [record])


def test_corrupted_archive_blocks_resume(tmp_path):
    (tmp_path / "MODELS.zip").write_bytes(b"damaged")
    sealed_write(tmp_path / "verified.json", {"archive": "old", "manifest": "same"})
    with pytest.raises(ValueError, match="archive"):
        export._replay(tmp_path, {fit.SEAL: "same"}, tmp_path, 1)


def test_response_attestation_rejects_an_unrelated_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="Unrecognized response"):
        export._check_repair(None, None, None, tmp_path, {"rule": {"choice": "other"}})
    receipt = {"choices": [{"id": "focused0-aligned0", "model": {"point": [2]}}]}
    sealed_write(tmp_path / "focused0.json", {"value": receipt})
    with pytest.raises(ValueError, match="checkpoint"):
        export._check_repair(
            None,
            None,
            None,
            tmp_path,
            {"rule": {"choice": "focused0-aligned0", "model": {"point": [1]}}},
        )
