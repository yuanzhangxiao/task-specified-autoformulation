"""The numerical verification layers must not depend on a known benchmark."""

import numpy as np
import pytest

from scripts.coupled_revision import labels, protocol, records, trial
from tests.test_coupled_revision_rank import _task


def synthetic_run(folder):
    study = _task()
    grid = study.grid()
    model = study.team.initial()
    base = {"id": "origin", "model": model, "review": study.review(model, grid)}
    parent = {"grid": grid, "base": base}
    trial.save(folder, "origin", "k", lambda: parent)
    before = protocol.prepare(study, "", folder, "k")
    ready = before["ready"]
    a = protocol.finish(study, folder, "k", ready)
    reply = ["T/(1+T**2)", "exp(-abs(T))", "T**3"] if before["packet"] else None
    c = protocol.finish(study, folder, "k", ready, hybrid=True, response=reply)
    _, arms, _ = protocol.models(folder, "k", ready, a, c)
    return study, parent, arms, before, reply


def test_repeat_with_unknown_signal_names(tmp_path):
    tmp_path.joinpath("original").mkdir()
    study, parent, arms, before, response = synthetic_run(tmp_path / "original")
    new = labels.anonymize(study)
    assert set(new.team.law.levels).isdisjoint(study.team.law.levels)
    assert new.rows[0]["trajectory_id"] != study.rows[0]["trajectory_id"]
    assert new.rows[0]["targets"].keys() == new.scales.keys()
    np.testing.assert_array_equal(new.observations, study.observations)
    tmp_path.joinpath("blind").mkdir()
    result = labels.repeat(
        tmp_path / "blind", "r", study, parent, arms, before, response
    )
    assert all(r["stable_selected"] and r["stable_slots"] for r in result.values())
    with pytest.raises(ValueError, match="provider request"):
        labels.repeat(
            tmp_path / "blind",
            "r",
            study,
            parent,
            arms,
            before | {"packet": {"other": 1}},
            response,
        )


def test_unbound_case_rejected():
    with pytest.raises(ValueError, match="needs replay"):
        records.same(["a", 1], ["b", 1], "needs replay")


def test_every_granted_slot_reconciled_and_overcharges_refused(tmp_path):
    from copy import deepcopy

    from scripts.coupled_revision import ledger

    _, parent, arms, before, reply = synthetic_run(tmp_path)
    from autoformalism.staged_topology import content_hash

    contest = (
        trial.source(tmp_path, "competition", content_hash([before["ready"], reply]))
        if reply
        else trial.source(tmp_path, "round_two", "k")
    )
    proof = ledger.recount(tmp_path, "k", parent, arms, contest)
    assert {k: seq[-1]["winner"] for k, seq in proof.items()} == {
        k: v["id"] for k, v in arms.items()
    }
    assert all(ledger.cost(v["slots"])["slots"] == 8 for v in arms.values())
    tampered = deepcopy(arms)
    tampered["A"]["slots"][3]["calls"] = 37
    with pytest.raises(ValueError, match="budget"):
        ledger.recount(tmp_path, "k", parent, tampered, contest)
    tmp_path.joinpath("fit-extra-intent.json").write_text("{}")
    with pytest.raises(ValueError, match="Unaccounted"):
        ledger.recount(tmp_path, "k", parent, arms, contest)


def test_numerical_panel_compares_entire_signals():
    from scripts.coupled_revision.audit import panel_id

    def entry(u, v):
        return {
            "time": [0, 1],
            "inputs": {"a": u, "b": v},
            "auxiliaries": {},
            "covariates": {},
            "targets": {"o": [1, 2]},
        }

    a, b = [2, 3], [3, 4]
    orig = [entry(a, b), entry(b, a)]
    swapped = [entry(b, a), entry(a, b)]
    assert panel_id(orig) == panel_id(swapped)
    assert panel_id(orig) != panel_id([entry(a, b)] * 2)
    orig[0]["inputs"].pop("a")
    with pytest.raises(ValueError, match="panel"):
        panel_id(orig)
