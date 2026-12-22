"""Controls for the one-shot original-equations restart."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import orion_feature_restart as restart
from scripts.feature_revision import fit, rank
from tests.test_coupled_revision_system import term
from tests.test_orion_feature_fit import _focus, _report, _row
from tests.test_protected_rehearsal_nominate import example


def _run(warm, *, limit=36, fail=False):
    t = np.linspace(0, 1, 41)
    rows = [_row("example", t, y=t, secondary=t)]
    origin = np.c_[0.5 * t, t]
    jac = np.zeros((len(t), 2, 2))
    jac[:, 0, 0] = 0.5 * t
    jac[:, 1, 1] = t
    calls = []

    def evaluate(z):
        calls.append(None if z is None else z.tolist())
        if fail and z is not None:
            raise ArithmeticError("invalid")
        return (origin if z is None else origin + jac @ z), jac

    options = rows, ["y", "secondary"], evaluate
    focus, refs = _focus("end"), [_report(rows, origin)]
    saved = deepcopy(refs)
    answer = restart._solve(*options, focus, refs, np.asarray(warm, float), limit)
    assert answer["calls"] == len(calls) <= limit and refs == saved
    assert calls[0] is None
    if any(warm) and limit > 1:
        assert calls[1] == list(warm)
    for z in answer["checkpoints"]:
        assert z in calls and max(map(abs, z)) <= 1
    if not any(warm):
        cold = restart.solver.solve(*options, focus=focus, references=refs, limit=limit)
        assert answer["checkpoints"] == cold["checkpoints"]
        assert answer["calls"] == cold["calls"]
    return answer


@pytest.mark.parametrize(
    "warm,expected",
    [([0.4, 0.2], "projection"), ([0.4, 0], "deletion"), ([0, 0], "cold_fallback")],
)
def test_box_and_safe_origin_stay_fixed(warm, expected):
    record = _run(warm)
    assert record == _run(warm) and record["start"] == expected
    if expected == "projection":
        assert record["start_z"][0] > 0.39 and abs(record["start_z"][1]) < 1e-4
    assert record["checkpoints"][0][0] > 0.99
    assert all(abs(v[1]) < 1e-4 for v in record["checkpoints"])


def test_projection_backtracking_and_budget(monkeypatch):
    monkeypatch.setattr(restart, "_project", lambda *_: np.array([0.7, 0.0001]))
    safe = _run([0.7, 0.4])
    assert safe["start"] == "projection" and 1 <= safe["halvings"] <= 7
    failed = _run([1, 1], limit=6, fail=True)
    assert failed["failures"] == 5 and not failed["checkpoints"]
    assert failed["start"] == "cold_fallback"
    with pytest.raises(ValueError, match="Invalid restart"):
        _run([1.2, 0])
    with pytest.raises(ValueError, match="budget"):
        _run([0, 0], limit=37)


@pytest.mark.parametrize("mode", ["term", "route"])
def test_remap_lag_or_appended_term_without_reopening_other_coordinates(mode):
    s, grid, proof, anchor, _ = example("lag")
    group = rank.screen(s, proof, grid, anchor)["groups"][0]
    old = term("T") | {"axes": [[2, 0.0, 1.0], [2, 0.0, 1.0]]}
    anchor = anchor | {"model": {"point": [1.0, 0.1], "terms": [old]}, "route": None}
    group = group | {"coords": [1, 0]}
    _, start, route, coords, steps = fit.coordinates(s, anchor, group, mode)
    inserted = 1 if mode == "term" else 2
    if mode == "route":
        assert route["kind"] == "lag" and start["terms"][0]["axes"][0][0] == 3
    z = [0.1] * inserted + [0.25, -0.3]
    model = restart.system.shift(start, coords, steps, z)
    selected = {"mode": mode, "rule": {"route": route, "model": model}, "z": z}
    ids, span, warm = restart._box(s, s, anchor, group, selected)
    assert ids == [1, 0] and warm.tolist() == [0.25, -0.3]
    np.testing.assert_array_equal(span, steps[inserted:])
    selected["z"][-1] = 0
    with pytest.raises(ValueError, match="Changed selected checkpoint"):
        restart._box(s, s, anchor, group, selected)


def test_both_grids_and_every_gain_must_match():
    full = {
        "passes": True,
        "independent": {},
        "new_complete": [(0, 1, "end")],
        "new_tests": [(0, 1, "end"), (1, 1, "high_level")],
        "gains": {"events": [0]},
        "grids": {"check": {"nmse": 0.001}, "fine": {"nmse": 0.1}},
    }
    a = deepcopy(full)
    assert restart._result(full, a)["replacement"]
    a["grids"]["check"]["nmse"] += 6e-5
    assert not restart._result(full, a)["replacement"]
    a = deepcopy(full)
    a["grids"]["fine"]["nmse"] += 0.00011
    assert not restart._result(full, a)["replacement"]
    a = deepcopy(full)
    a["new_tests"].pop()
    out = restart._result(full, a)
    assert out["admissible_with_all_gains"] and out["near"] and not out["replacement"]
    assert not restart._result(full, full | {"passes": False})["replacement"]
    assert not restart._result(full, full | {"independent": None})["replacement"]


def test_resume_binds_decision(tmp_path, monkeypatch):
    from types import SimpleNamespace

    panel = SimpleNamespace(refs={"a": {"public": "tag"}}, public=tmp_path)
    decision = {
        "events": 1,
        "artifact_sha256": "choice_a",
        "decisions": {"single_edit": {"selected": {"mode": "term", "index": 0}}},
    }
    monkeypatch.setattr(restart.assemble, "read_public", lambda *_: ("", [{}]))
    monkeypatch.setattr(
        restart.cohort, "case", lambda *_: (None, decision, {"groups": [{}]}, {})
    )
    seen = []

    def fake(*_):
        seen.append(True)
        return {"calls": 1}

    monkeypatch.setattr(restart, "_packet", fake)
    args = panel, tmp_path, "plan", "a"
    assert restart._task(*args) == restart._task(*args) == {"calls": 1}
    assert len(seen) == 1
    decision["artifact_sha256"] = "different"
    with pytest.raises(ValueError, match="plan"):
        restart._task(*args)
