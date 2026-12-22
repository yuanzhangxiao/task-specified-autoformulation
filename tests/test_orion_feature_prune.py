"""Synthetic controls for post-selection deletion with no optimization."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import orion_feature_prune as prune
from scripts.graph_release import locks
from tests.test_orion_feature_contribution import _case


def _control(monkeypatch, *, inherited=False):
    study, _, proof, parent, before, group, choice, _, grid = _case(
        "direct", inherited=inherited
    )
    # The synthetic fixture supplies a compiled team, not a serialized constructor.
    # Still exercise graph, domain, independent integrator and feature audits.
    monkeypatch.setattr(prune.system.System, "load", lambda *_: study.team)
    args = study, proof, group, [before["fine"]], before["check"]
    with_edit = choice["rule"] | {"parts": grid["fine"]}
    reduced = parent | {
        "parts": grid["fine"],
        "model": prune.removal._remove(study.team.law, parent, choice),
    }
    full = prune._assess(*args, with_edit, grid, choice["mode"])
    assert full["passes"] and full["independent"]["agreement_sd"] < 1e-5
    return full, args, reduced, grid


@pytest.mark.parametrize("inherited", [False, True])
def test_deletion_preserves_only_the_jointly_retuned_coordinates(
    monkeypatch, inherited
):
    full, args, rule, grid = _control(monkeypatch, inherited=inherited)
    before = deepcopy(rule)
    reduced = prune._assess(*args, rule, grid, "refit")
    outcome = prune._compare(full, reduced)
    assert rule == before and reduced["independent"] and not reduced["violations"]
    assert outcome["admissible_with_all_gains"] is inherited
    assert outcome["focal_events_lost"] == ([] if inherited else [1])
    assert bool(outcome["complete_gains_lost"]) != inherited
    for key in ("check", "fine"):
        g = reduced["grids"][key]
        assert g["gains"]["focal"] == int(inherited)
        assert g["delta"] == g["nmse"] - g["baseline"]
        assert outcome["removal_delta"][key] == g["nmse"] - full["grids"][key]["nmse"]


def test_losing_a_guard_blocks_even_an_identical_repair(monkeypatch):
    full, args, rule, grid = _control(monkeypatch, inherited=True)
    old = deepcopy(args[3][0])
    old["nmse"] = 0.0
    # Simulate a much stricter historical loss commitment on the fine grid.
    old["events"] = {k: dict.fromkeys(row, 0.0) for k, row in old["events"].items()}
    old["per_target"] = dict.fromkeys(old["per_target"], 0.0)
    # A small mismatch still resolves the feature on both grids.
    model = rule["model"]
    rule["model"] = model | {"point": [*model["point"][:-1], 0.98]}
    out = prune._assess(*args[:3], [old, *args[3]], args[4], rule, grid, "refit")
    assert out["earlier_violations"][0] and out["violations"]
    result = prune._compare(full, out)
    assert result["focal_events_lost"] == []
    assert not result["admissible_with_all_gains"]


def test_equal_counts_are_not_equal_repairs(monkeypatch):
    full, *_ = _control(monkeypatch, inherited=True)
    fake = deepcopy(full)
    fake["new_complete"][0] = (8, 9, "low_timing")
    result = prune._compare(full, fake)
    assert result["complete_gains_lost"] == full["new_complete"][:1]
    assert not result["admissible_with_all_gains"]


def test_failed_reconstruction_is_unresolved(monkeypatch):
    full, args, rule, grid = _control(monkeypatch, inherited=True)

    def fail(*args):
        raise ArithmeticError("alternate forecast failed")

    monkeypatch.setattr(prune.audit, "_check", fail)
    out = prune._assess(*args, rule, grid, "refit")
    assert "independent_replay" in out["violations"]
    result = prune._compare(full, out)
    assert result == {"status": "unresolved", "admissible_with_all_gains": False}
    with pytest.raises(ValueError, match="Unverified"):
        prune._compare(out, full)


def test_resume_rejects_different_decision_or_altered_result(tmp_path, monkeypatch):
    from types import SimpleNamespace

    panel = SimpleNamespace(refs={"packet": {"public": "abc"}}, public=tmp_path)
    picked = {"mode": "term", "index": 0, "rule": {"choice": "test"}, "violations": []}
    decision = {
        "events": 1,
        "artifact_sha256": "a",
        "decisions": {"single_edit": {"selected": picked}},
        "choices": {"test": {"rule": picked["rule"]}},
    }
    monkeypatch.setattr(prune.assemble, "read_public", lambda *_: ("", [{}]))
    monkeypatch.setattr(
        prune.cohort, "case", lambda *_: (None, decision, {"groups": [{}]}, {})
    )
    seen = []

    def run(*_):
        seen.append(1)
        return {"test": True}

    monkeypatch.setattr(prune, "_packet", run)
    args = panel, tmp_path, "pin", "packet"
    assert prune._task(*args) == prune._task(*args) == {"test": True}
    assert len(seen) == 1
    decision["artifact_sha256"] = "b"
    with pytest.raises(ValueError, match="plan"):
        prune._task(*args)
    decision["artifact_sha256"] = "a"
    file = tmp_path / "abc.json"
    assert sealed_read(file)["value"] == locks.plain({"test": True})
    file.write_text(file.read_text().replace("true", "false"))
    with pytest.raises(ValueError, match="digest"):
        prune._task(*args)
