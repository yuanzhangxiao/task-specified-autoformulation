"""Training-only, two-output replay after deleting a private external term."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import (
    candidate_fitting,
    decay_refit,
    indirect_refit,
    indirect_search,
)
from autoformalism.research import (
    trajectory_function_fitting as solver,
)
from autoformalism.staged_topology import content_hash
from scripts import run_candidate_revisions as revisions
from tests.test_indirect_route import _case


def _study():
    """Generate two synthetic schedules with a delayed loss and no bypass."""
    c, s = _case()
    t = np.arange(31, dtype=float)
    train = [
        {
            "trajectory_id": "train_" + label,
            "time": t.tolist(),
            "covariates": {},
            "auxiliaries": {"base": [1.0] * len(t)},
            "targets": {"flow": [4.0] * len(t), "stock": [20.0] * len(t)},
            "inputs": {
                "rain": ((t >= 3) & (t <= 6)).astype(float).tolist(),
                "pulse": (dose * (t == 8)).tolist(),
            },
        }
        for label, dose in (("a", 0.0), ("b", 1.0))
    ]
    p = s["formula"]["parameters"] | {"extra": -0.002}
    labels = ["flow", "stock"]
    model = solver._Rollout(s["graph"], s["formula"], labels, 8)
    values = model.run(
        [model.record(r) for r in solver._rows(train, "train")],
        [0.0 if n == "extra" else p[n] for n in model.parameters],
    )
    for row, (y, _) in zip(train, values, strict=True):
        row["targets"] = {name: v.tolist() for name, v in zip(labels, y, strict=True)}
    engine = indirect_refit._engine(c, s, train, 4)
    f, replay = engine.replay({"parameters": p})
    report = candidate_fitting._describe(engine, f, replay)
    conflict = {
        "driver": "pulse",
        "on": "train_b",
        "off": "train_a",
        "target": "flow",
        "start": 8,
        "step": 1.0,
    }
    timing = {
        "training_only": True,
        "promoted": False,
        "status": "review_child",
        "conflict": conflict,
        "report": report,
        "curves": replay["curves"],
        "references": [f],
        "diagnostic": {"reference_sha256": content_hash([f, train])},
        "comparisons": indirect_refit._pairs(report, conflict),
        "proposal": {
            "spec": s,
            "rate_parameter": "q",
            "target_gains": ["direct", "slow"],
        },
    }
    return c, s, train, timing


def test_remove_refit_and_resume(tmp_path, monkeypatch):
    c, s, t, trial = _study()
    original = deepcopy((c, s, t, trial))
    packet = {"contract": c, "train": t}
    result = revisions.check_indirect(tmp_path, "demo", "root", packet, s, trial)
    assert (c, s, t, trial) == original and not result["promoted"]
    assert (
        "removed" in result["passing_arms"] and "timing_only" in result["passing_arms"]
    )
    rows = result["attempts"]
    assert {"protected_timing", "protected_joint", "amplitude_joint"} <= set(
        result["passing_arms"]
    )
    assert result["area_policy"]["reference"]["relative_error"] == pytest.approx(0)
    assert result["feedback"]["action"] == "review_preserved_response"
    assert not result["feedback"]["fixed_downstream_grid_excluded"]
    assert all(r["area_preserved"] for r in rows if r["status"] == "review_child")
    assert [row["arm"] for row in rows].count("timing_only") == 9
    assert rows[0]["nmse"] == pytest.approx(0, abs=1e-15)
    assert rows[0]["changed_other_events"] == []
    for name in ("disposal", "downstream", "joint"):
        assert len([row for row in rows if row["arm"] == name]) == 2
    monkeypatch.setattr(
        indirect_refit, "run", lambda *args: pytest.fail("refit on resume")
    )
    assert (
        revisions.check_indirect(tmp_path, "demo", "root", packet, s, trial) == result
    )
    with pytest.raises(ValueError, match="identity"):
        revisions.check_indirect(tmp_path, "demo", "changed", packet, s, trial)


def test_protect_every_reference_and_test_path():
    c, s, t, timing = _study()
    engine = indirect_refit._engine(c, s, t, 4)
    edit = indirect_refit.indirect_route.propose(
        c,
        s,
        driver="pulse",
        target="flow",
        parameters=timing["report"]["fit"]["parameters"],
    )
    # The direct input is still present in this engine and survives a cut.
    assert not indirect_refit.path_check(
        engine, edit, timing["report"]["fit"]["parameters"], timing["conflict"]
    )["passed"]
    child = indirect_refit._engine(c, edit["spec"], t, 4)
    duplicate = deepcopy(timing["report"])
    duplicate["landmarks"][0]["reversal_retained"] = True
    anchors = [duplicate, timing["report"]]
    result = indirect_refit._evaluate(
        child, edit, anchors, timing, {"parameters": edit["parameters"]}, "removed"
    )
    assert (
        result["status"] == "declined" and result["lost"][0] and not result["lost"][1]
    )
    assert result["path"]["passed"]
    for check in result["path"]["checks"]:
        assert check["stock_response_after_cut"] == 0.0 and check["upstream_unchanged"]
    assert result["upstream_fixed"] and result["nmse"] == pytest.approx(0)
    assert "extra" not in result["fit"]["parameters"]


def test_unsupported_or_changed_parent_is_never_refit():
    c, s, t, trial = _study()
    assert (
        indirect_refit.run(c, s, t, trial | {"status": "declined"})["status"]
        == "unsupported"
    )
    assert indirect_refit.run(c | {"removal": None}, s, t, trial)["trials"] == []
    with pytest.raises(ValueError, match="unpromoted"):
        indirect_refit.run(c, s, t, trial | {"promoted": True})
    with pytest.raises(ValueError, match="fold"):
        indirect_refit.run(c, s, t[1:], trial)
    altered = deepcopy(trial)
    altered["curves"][0]["predicted"]["flow"][1] += 1
    with pytest.raises(ValueError, match="replay"):
        indirect_refit.run(c, s, t, altered)
    t[0]["trajectory_id"] = "val_case"
    with pytest.raises(ValueError):
        indirect_refit.run(c, s, t, trial)


def test_rate_grid_and_local_coordinate_checks():
    c, s, t, timing = _study()
    edit = indirect_refit.indirect_route.propose(
        c,
        s,
        driver="pulse",
        target="flow",
        parameters=timing["report"]["fit"]["parameters"],
    )
    engine = indirect_refit._engine(c, edit["spec"], t, 4)
    proposal = timing["proposal"]
    active = dict(indirect_search.coordinates(edit, proposal))
    assert set(active["disposal"]) == {"log_lag", "read", "loss"}
    assert set(active["joint"]) == {"log_lag", "read", "s", "direct", "slow", "q"}
    assert "rain_gain" not in active["joint"]
    with pytest.raises(ValueError, match="Inconsistent"):
        indirect_search.coordinates(edit, proposal | {"target_gains": ["extra"]})
    with pytest.raises(ValueError, match="frozen"):
        indirect_search.RouteSearch(
            engine, ["rain_gain", "extra"], [timing["report"]], timing["comparisons"]
        )
    with pytest.raises(ValueError, match="outside"):
        decay_refit._fit_local(
            engine,
            proposal
            | {"parameters": edit["parameters"], "gains": proposal["target_gains"]},
            timing["conflict"],
            [timing["report"]],
            fixed_time=0.25,
        )
    assert (
        indirect_refit.summary(
            indirect_refit.run(c, s, t, timing | {"status": "declined"})
        )["passing_arms"]
        == []
    )
