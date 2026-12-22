"""Training-only removal checks using known synthetic ODE coefficients."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_feature_contribution as removal
from scripts.feature_revision import experiment, features, select
from scripts.graph_release import locks, release
from scripts.protected_rehearsal import wiring
from tests.test_coupled_revision_system import term
from tests.test_phase_c_run_cohort import packet
from tests.test_protected_rehearsal_nominate import example


def _case(kind="direct", *, inherited=False):
    study, grid, proof, base, _ = example(kind)
    law = study.team.law
    route = {"port": 0, "driver": "b", "scale": 1.0, "kind": kind}
    point = [1.0] if kind == "direct" else [1.0, float(np.log(0.8))]
    model = wiring.convert(law, base["model"], kind, point)
    rule = {
        "choice": "selected",
        "route": route,
        "model": model,
        "target": law.targets[0],
    }
    parent = {"model": base["model"], "route": None}
    if inherited:
        # Nearly all improvement comes from a changed *existing* route gain.
        parent = rule | {
            "model": wiring.convert(law, base["model"], kind, [0.1, *point[1:]])
        }
        rule = rule | {
            "model": {"point": [*model["point"], 1e-8], "terms": [term("T")]}
        }
    local = experiment._bind(study, proof, parent)
    full = experiment._bind(study, proof, rule)

    def reports(s, m):
        return {k: removal._replay(s, m, grid[k])[1] for k in removal.GRIDS}

    before = reports(local, parent["model"])
    after = reports(full, rule["model"])
    group = features.groups(before["fine"])[0]
    gains = features.gains(group, [(before[k], after[k]) for k in removal.GRIDS])
    assert gains["events"] == [1]
    selected = {
        "rule": rule,
        "mode": "term" if inherited else "route",
        "index": 0,
        "gains": gains,
        "violations": [],
    }
    return (
        study,
        local,
        proof,
        parent,
        before,
        group,
        selected,
        {"rule": rule, "report": after["fine"]},
        grid,
    )


@pytest.mark.parametrize("kind", ["direct", "lag"])
def test_remove_only_new_route_or_term(kind):
    args = _case(kind)
    saved = deepcopy(args[6])
    lost = removal._choice(*args)
    assert args[6] == saved
    assert lost["status"] == "ok" and lost["changed_both"]
    assert lost["lost_both"] == [args[0].rows[1]["trajectory_id"]]
    assert len(lost["lost_tests_both"]) == lost["focal_tests"] > 0
    assert not lost["lost_one_grid_only"]
    kept = removal._choice(*_case(kind, inherited=True))
    assert kept["status"] == "ok" and not kept["changed_both"]
    assert kept["focal_events"] == lost["focal_events"]
    assert kept["lost_both"] == kept["lost_tests_both"] == []
    assert all(0 < r["max_sd"] < removal.RESOLUTION_SD for r in kept["grids"].values())


def test_remove_lag_in_front_of_previous_term_preserves_refitted_values():
    study, *_ = _case()
    law = study.team.law
    old = term("T") | {"axes": [[2, 0.0, 1.0], [2, 0.0, 1.0]]}
    parent = {"model": {"terms": [old], "point": [1.0, 0.2]}, "route": None}
    refit = {"terms": [old], "point": [0.91, 0.26]}
    model = wiring.convert(law, refit, "lag", [1.0, 0.4])
    assert model["terms"][0]["axes"][0][0] == 3
    selected = {"mode": "route", "rule": {"route": {"kind": "lag"}, "model": model}}
    assert removal._remove(law, parent, selected) == refit
    model["terms"][0]["axes"][0][1] = 2.0
    with pytest.raises(ValueError, match="structure"):
        removal._remove(law, parent, selected)


def test_replay_failure_is_never_a_lost_repair(monkeypatch):
    args = _case()
    replay = removal._replay

    def broken(study, model, parts):
        if study is args[1] and parts == args[-1]["check"]:
            raise ArithmeticError("unstable")
        return replay(study, model, parts)

    monkeypatch.setattr(removal, "_replay", broken)
    result = removal._choice(*args)
    assert result["status"] == "failed" and result["lost_both"] is None
    assert result["grids"]["check"]["failure"] == "ArithmeticError"
    assert result["grids"]["fine"]["lost"]
    args[6]["gains"]["events"] = []
    with pytest.raises(ValueError, match="repairs"):
        removal._choice(*args)


def test_grid_disagreement_is_visible_and_cannot_count_as_a_common_loss(monkeypatch):
    args = _case()
    replay = removal._replay
    full = experiment._bind(args[0], args[2], args[6]["rule"])

    def divergent(study, model, parts):
        if study is args[1] and parts == args[-1]["check"]:
            return replay(full, args[6]["rule"]["model"], parts)
        return replay(study, model, parts)

    monkeypatch.setattr(removal, "_replay", divergent)
    result = removal._choice(*args)
    assert result["status"] == "grid_unresolved" and not result["changed_both"]
    assert result["lost_one_grid_only"] == result["focal_events"]
    assert not result["lost_both"] and not result["changed_focal_events_both"]


def test_sealed_shared_decision_resume_and_changed_packet(tmp_path, monkeypatch):
    root, public, source, dest = (
        tmp_path / n for n in ("connected-root", "public", "fit", "diagnostic")
    )
    public.mkdir()
    path = packet(public / "case")
    text, rows = release.packet(path)
    tag = content_hash([text, rows])
    spec = {"public": tag, "count": len(rows)}
    receipt = root / "connected" / tag / "selection.json"
    receipt.parent.mkdir(parents=True)
    roster = sealed_write(receipt, {"revision": "revision"})
    (root / "source").mkdir()
    refs = sealed_write(root / "source/parents.json", {"tasks": {"case": spec}})
    conn = root / "connected"
    origin = sealed_write(
        conn / "plan.json",
        {"code": {"source": "fixture"}, "config": {"inputs": refs["artifact_sha256"]}},
    )
    prior = sealed_write(
        conn / "manifest.json",
        {
            "plan": origin["artifact_sha256"],
            "tasks": {"case": {"selection": roster["artifact_sha256"]}},
        },
    )
    verified = sealed_write(
        conn / "verified.json",
        {
            "plan": prior["plan"],
            "manifest": prior["artifact_sha256"],
            "tasks": {"case": {}},
        },
    )
    # Keep the sealed plan and digest checks, without walking the complete
    # constructor dependency tree on every synthetic restart.
    monkeypatch.setattr(experiment, "identity", lambda: {"connected": origin["code"]})
    source.mkdir()
    pin = locks.pin(
        source,
        experiment.config(verified["artifact_sha256"], True, False),
        experiment.identity(),
    )
    folder, key = removal.protocol.assignment(source, pin, spec)
    folder.mkdir(parents=True)
    s, local, proof, parent, before, _, selected, saved, grid = _case()
    decisions = {
        p: {"selected": selected if p in {"partial", "any"} else None}
        for p in select.POLICIES
    }
    item = sealed_write(
        folder / "decision.json",
        {
            "key": key,
            "public": tag,
            "source": "revision",
            "events": len(rows),
            "grid": grid,
            "receipts": {},
            "decisions": decisions,
            "choices": {"selected": saved},
        },
    )
    sealed_write(
        source / "manifest.json",
        {"plan": pin, "tasks": {"case": item["artifact_sha256"]}},
    )
    monkeypatch.setattr(
        experiment,
        "baseline",
        lambda *_: (
            {"prefix": {"grid": grid}, "artifact_sha256": "revision"},
            None,
            proof,
            s,
            [],
        ),
    )
    monkeypatch.setattr(
        experiment,
        "restore",
        lambda *_: (s, local, proof, parent, [before["fine"]], before["check"]),
    )
    args = root, public, source, dest
    result = removal.diagnose(*args)
    assert (
        result["totals"]["unique_structural_choices"]
        == result["totals"]["focal_losses_both"]
        == 1
    )
    assert result["tasks"]["case"]["choices"]["selected"]["policies"] == [
        "any",
        "partial",
    ]
    monkeypatch.setattr(removal, "_packet", lambda *_: pytest.fail("Repeated replay"))
    monkeypatch.setattr(
        experiment, "identity", lambda: pytest.fail("Repeated upstream identity")
    )
    assert result == removal.diagnose(*args) == sealed_read(dest / "summary.json")
    (path / "proposer_prompt.txt").write_text(text + " changed")
    with pytest.raises(ValueError, match="Training inputs"):
        removal.diagnose(*args)
    (path / "proposer_prompt.txt").write_text(text)
    (folder / "decision.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        removal.diagnose(*args)
