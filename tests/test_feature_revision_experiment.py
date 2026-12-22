"""Receipt binding, independent arms, data boundaries and reproducible fits."""

from copy import deepcopy

import pytest

from scripts.feature_revision import experiment, features, fit, select
from scripts.protected_rehearsal import run, search
from tests.test_protected_rehearsal_nominate import example


def test_shared_slots_restart_and_separate_triggers(tmp_path, monkeypatch):
    s, grid, proof, base, _ = example("direct")
    check, coarse = fit.replay(s, base["model"], grid)
    baseline = base | {"target": None, "route": None}
    job = search.Search(s, tmp_path, "session", grid)
    args = (job, proof, baseline, [check["report"]], coarse, list(select.POLICIES))
    screen, slots, answers = experiment.evaluate(*args, compare=True)
    assert len(screen["groups"]) > 0
    assert all(g["misses"] == 1 for g in screen["groups"])
    assert not answers["bounded"]["slots"]
    assert not answers["bounded"]["selected"]
    assert answers["any"]["selected"]["mode"] == "route"
    assert answers["any"]["selected"]["gains"]["focal"] == 1
    assert not any(s["objective"] == "ordinary" for s in slots.values())

    def no_repeat(*args):
        raise AssertionError("reused solver")

    monkeypatch.setattr(fit, "attempt", no_repeat)
    assert experiment.evaluate(*args, compare=True) == (screen, slots, answers)
    with pytest.raises(ValueError, match="plan"):
        experiment.evaluate(search.Search(s, tmp_path, "other", grid), *args[1:])


def test_fine_and_coarse_checks_must_agree(tmp_path):
    s, grid, proof, b, _ = example()
    check, coarse = fit.replay(s, b["model"], grid)
    job = search.Search(s, tmp_path, "a", grid)
    before = check["report"]
    result, _, decisions = experiment.evaluate(
        job, proof, b | {"route": None, "target": None}, [before], coarse, ["any"]
    )
    trial = decisions["any"]["selected"]
    group = result["groups"][trial["index"]]
    assert features.groups(before)[trial["index"]]["focus"] == group["focus"]
    measured = experiment._inspect(
        s, proof, trial, [before], coarse, grid, result, True
    )
    assert measured["report"]["nmse"] == trial["nmse"]
    corrupt = deepcopy(trial)
    corrupt["gains"]["focal"] = 12
    with pytest.raises(ValueError, match="Changed"):
        experiment._inspect(s, proof, corrupt, [before], coarse, grid, result, True)


def test_refuse_alias_and_conflicting_manifests(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        experiment.run_all(tmp_path, tmp_path / "public", tmp_path / "reused")
    with pytest.raises(ValueError, match="worker"):
        experiment.run_all(tmp_path, tmp_path, tmp_path, 0)
    folder, key = experiment.protocol.assignment(tmp_path, "p", {"public": "abc"})
    folder.mkdir(parents=True)
    experiment.sealed_write(folder / "decision.json", {"key": key, "receipts": {}})
    experiment.sealed_write(folder / "unplanned.json", {"value": 1})
    with pytest.raises(ValueError, match="receipts"):
        run.check_folder(folder, key)
