"""Protocol and recovery tests use synthetic public training trajectories."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import integrated_specification
from autoformalism.staged_topology import content_hash
from scripts import protected_response as protected
from scripts import response_trials as trials
from scripts import run_response_rehearsal as study
from scripts import score_response_rehearsal as score
from tests.test_candidate_fitting import _case
from tests.test_response_rehearsal import _example


def _restricted(tmp_path):
    c, s, data = _case()
    data[0]["inputs"]["d"][1] = 2.25
    data[0]["targets"]["y"] = [3, 4.625, 6.25, 7.25]
    parent = trials.fitting.fit_candidate(c, s, data, calls_per_start=90, guarded=True)
    packet = {
        "contract": c,
        "train": data,
        "responses": trials.joint_construction.requests(
            c, data, integrated_specification.assess(c, data)
        ),
    }
    # Leave the equations intact while weakening the one exposed response.
    parent["fit"]["parameters"]["b"] = 0.8
    selected = trials.integrated_recovery._selected(parent)
    e = trials._engines(packet, s, 100)[0]
    selected.update(trials.fitting._describe(e, *e.replay(parent["fit"])))
    parent["fit"] = selected["fit"]
    trial = trials.investigate(
        tmp_path / "limited", packet, s, parent, content_hash(parent)
    )
    winner = study._nominate({"p00": trial})
    assert winner and winner[2]["name"] == "unchanged"
    return packet, winner, (s, parent), trial["pair"]


def test_two_start_protected_recovery_resume_and_binding(tmp_path):
    args = _restricted(tmp_path)
    before = deepcopy(args)
    receipt, model = protected.confirm(tmp_path, "pin", *args)
    assert before == args
    assert receipt["stages"][-1]["agreement"]
    assert receipt["status"] == "protected_agreement"
    assert receipt["search_calls"] > 0
    assert model["model"]["guarded"] and model["recovered"]
    assert model["model"]["fit"]["parameters"]["b"] == pytest.approx(2, abs=1e-5)
    assert all(not a["direction_bounds"] for a in receipt["stages"][-1]["attempts"])
    assert protected.confirm(tmp_path, "pin", *args) == (receipt, model)
    packet, winner, source, pair = args
    with pytest.raises(ValueError, match="parent"):
        protected.confirm(
            tmp_path,
            "pin",
            packet | {"train": packet["train"][1:]},
            winner,
            source,
            pair,
        )
    bad = deepcopy(winner)
    bad[3]["nmse"] += 0.01
    with pytest.raises(ValueError, match=r"winner|nomination"):
        protected.confirm(tmp_path, "pin", packet, bad, source, pair)


def test_incomplete_or_unsettled_attempts_do_not_authorize_forecasts(
    tmp_path, monkeypatch
):
    args = _restricted(tmp_path)
    monkeypatch.setattr(
        protected, "_search", lambda *_: ([{"calls": 12, "agreement": False}], [])
    )
    audit, model = protected.confirm(tmp_path, "pin", *args)
    assert model is None and audit["status"] == "restricted_only"
    assert audit["search_calls"] == 12
    attempts = [
        {"start": i, "shot": {"calls": 11}, "terminal_matches": False, "violations": []}
        for i in range(2)
    ]
    with pytest.raises(ValueError, match="budget"):
        protected._agreed(attempts, 10)
    assert not protected._agreed(attempts, 12)
    with pytest.raises(ValueError, match="two"):
        protected._agreed(attempts[:1], 12)


def test_protected_panel_and_omitted_event_isolation(tmp_path, monkeypatch):
    tasks, rows = _example(tmp_path, monkeypatch, rare=True)
    folder = tmp_path / "protected"
    parent = tmp_path / "base"
    study.base.run(parent, tasks=tasks, guarded=True)
    with pytest.raises(ValueError, match="Wrong input"):
        study.plan(tasks, parent)
    lock = study.run(folder, tasks=tasks, reuse=parent, protected=True)
    assert lock == study.run(folder, tasks=tasks, reuse=parent, protected=True)
    report = score.score(folder, parent, tasks)
    assert report == score.score(folder, parent, tasks)
    case = report["cases"][tasks[0]]
    assert case["decision"]["expected"] == 12
    assert not case["decision"]["passed"]
    key = next(
        k
        for k, v in study.base.splits([x["trajectory_id"] for x in rows]).items()
        if "train_11" in v
    )
    d = sealed_read(folder / tasks[0] / key / "choice.json")
    assert d["model"] is None and "trials" not in d
    assert d["reason"] == "missing schedule evidence"
    assert not (folder / tasks[0] / key / "protected").exists()
    rows[-1]["targets"]["y"][1] += 2
    with pytest.raises(ValueError, match="Wrong input"):
        score.score(folder, parent, tasks)
