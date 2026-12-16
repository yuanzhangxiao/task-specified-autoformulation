"""Untrusted options, contradiction, ambiguity and assignment checks."""

from __future__ import annotations

import json
from itertools import product

import pytest

from autoformalism.research import interpretation_constraints as c

DATA = {
    "channels": {
        "targets": ["volume", "gauge"],
        "external_inputs": ["dial", "pulse"],
        "auxiliaries": ["pump"],
        "fixed_covariates": [],
    },
    "lines": {
        "L1": "Read volume and gauge.",
        "L2": "The dial and pulse are inputs.",
        "L3": "The pump is an independent sink.",
        "L4": "The drive changes the volume.",
    },
    "private": "secret",
}
ROLE = {"kind": "path", "driver": "dial", "endpoint": "volume"}
SINK = {
    "kind": "delayed_removal",
    "driver": "gauge",
    "stock": "volume",
    "endpoint": "volume",
    "baseline": "pump",
}


def test_no_input_requirement_creates_a_path_and_forbidden_driver_is_removed():
    for roles in ([], [({"kind": "unresolved"}, None)]):
        assert c.solve(DATA, roles)["status"] == "unresolved"
    assert c.solve(DATA, [(ROLE, None)], ["dial"])["status"] == "unresolved"
    assert c.solve(DATA, [(ROLE, None)], ["pulse"])["options"] == {"R1": ROLE}
    with pytest.raises(ValueError):
        c.solve(DATA, [(ROLE, None)], ["unknown"])


def test_single_binding_is_forced_and_ambiguity_is_preserved():
    data = DATA | {
        "lines": DATA["lines"] | {"L5": "Observe gauge.", "L6": "Measure volume."}
    }
    sources = {"driver": "L5", "stock": "L6", "endpoint": "L6", "baseline": "L3"}
    plan = c.solve(data, [(SINK, sources)])
    assert c.select(data, ["L4"], plan, None) == (
        SINK | {"endpoint": "latent"},
        "unique",
    )
    assert c.question(data, ["L4"], plan) is None
    with pytest.raises(ValueError):
        c.select(data, ["L4"], plan, {"choice": "uncertain"})
    sources["driver"] = sources["stock"] = "L1"
    plan = c.solve(data, [(SINK, sources)])
    assert len(plan["options"]) == 2
    assert {o["endpoint"] for o in plan["options"].values()} == {"latent"}
    assert plan["status"] == "question"


def test_ask_only_where_the_domains_differ_and_allow_abstention():
    plan = c.solve(DATA, [(ROLE, {"driver": "L2", "endpoint": "L1"})])
    assert len(plan["options"]) == 4
    request = c.question(DATA, ["L4"], plan)
    assert "secret" not in str(request)
    assert json.loads(request["messages"][1]["content"])["differences"] == [
        "driver",
        "endpoint",
    ]
    for reply in (
        None,
        {"choice": "uncertain", "evidence": "none"},
        {"choice": "R1", "evidence": "none"},
    ):
        assert c.select(DATA, ["L4"], plan, reply)[0] == c.UNKNOWN
    for bad in (
        {"choice": "R999", "evidence": "L4"},
        {"choice": "R2", "evidence": "L1"},
    ):
        with pytest.raises(ValueError):
            c.select(DATA, ["L4"], plan, bad)
    assert (
        c.select(DATA, ["L4"], plan, {"choice": "R2", "evidence": "L4"})[0]
        == plan["options"]["R2"]
    )


def test_matching_agrees_with_enumerating_joint_assignments():
    skip = {"kind": "no_requirement"}
    other = ROLE | {"endpoint": "gauge"}
    choices = [(ROLE,), (ROLE, other), (skip,), (ROLE, skip), (ROLE, other, skip)]
    for sets in product(choices, repeat=3):
        options = {
            str(i): c.solve(DATA, [(v, None) for v in group])
            for i, group in enumerate(sets)
        }
        observed = c.distinct(options)
        good = []
        for combination in product(*sets):
            active = [str(x) for x in combination if x != skip]
            if len(active) == len(set(active)):
                good.append(combination)
        for i in range(3):
            assert {str(x) for x in observed[str(i)]["options"].values()} == {
                str(x[i]) for x in good
            }


def test_explicit_silence_is_rechecked_and_overflow_cannot_create_uniqueness(
    monkeypatch,
):
    plan = c.short_plan(DATA, ["L4"], {"relation": {"kind": "no_requirement"}})
    assert plan["status"] == "question"
    assert ROLE in plan["options"].values()
    assert c.short_plan(DATA, ["L4"], None)["status"] == "unresolved"
    monkeypatch.setattr(c, "MAX_ASSIGNMENTS", 1)
    large = c.solve(DATA, [(ROLE, {})])
    assert large["status"] == "over_budget" and not large["options"]
    assert c.select(DATA, ["L4"], large, None)[0] == c.UNKNOWN


def test_grouped_options_do_not_permit_recombining_exclusive_alternatives(monkeypatch):
    monkeypatch.setattr(c, "FLAT_MENU", 1)
    second = ROLE | {"driver": "pulse", "endpoint": "gauge"}
    p = c.solve(DATA, [(ROLE, None), (second, None)])

    def pick(relation):
        return c.select(DATA, ["L4"], p, {"choice": relation, "evidence": "L4"})

    assert pick(ROLE) == (ROLE, "reviewed")
    assert pick(ROLE | {"endpoint": "gauge"}) == (c.UNKNOWN, "inconsistent_choice")


def test_batch_is_frozen_and_deduplicates_clarifications(tmp_path):
    from scripts import run_constraint_reader as run

    item = {"data": DATA, "evidence": ["L4"], "plan": c.solve(DATA, [(ROLE, {})])}
    items = {"a": item, "b": item}
    idx = run.prepare(tmp_path, {}, items, "example")
    assert run.prepare(tmp_path, {}, items, "example") == idx
    assert len(idx["mapping"]) == 1
    assert len(next(iter(idx["mapping"].values()))["consumers"]) == 2
    with pytest.raises(ValueError):
        run.prepare(tmp_path, {}, items, "changed")


def test_no_forced_substitution_for_a_forbidden_or_repeated_driver():
    from autoformalism.research import interpretation_decision as final

    data = DATA | {"lines": DATA["lines"] | {"L5": "The dial drives volume."}}
    wide = c.solve(data, [(ROLE, {"driver": "L2"})], ["dial"])
    filtered = [r for r in wide["options"].values() if r["endpoint"] == "volume"]
    assert filtered == [ROLE | {"driver": "pulse"}]
    assert final.conflict(data, ["L5"], filtered[0])
    assert not final.conflict(data, ["L5"], ROLE)
    assert not final.conflict(data, ["L2"], filtered[0])
    assert not final.conflict(data, ["L1"], SINK | {"endpoint": "latent"})


def test_joint_decision_rechecks_final_assignments():
    from autoformalism.research import interpretation_decision as final

    text = """Use dial and pulse.
Predict volume.
Model a path from dial to volume.
Model a path from dial to volume again."""
    rows = [
        {
            "trajectory_id": "train_00",
            "time": [0],
            "inputs": {"dial": [1], "pulse": [1]},
            "targets": {"volume": [2]},
            "auxiliaries": {},
            "covariates": {},
        }
    ]
    silent = {"value": "unspecified", "evidence": "none"}
    data = c.clauses._context(text, rows)
    answers = {
        "mechanisms": {"obligations": [{"evidence": ["L3"]}, {"evidence": ["L4"]}]},
        "conditions": {
            "hidden_preparation": silent,
            "causal_initialization": silent,
            "initial_reading": silent,
            "nonnegative": {"volume": silent},
        },
        "inputs": {
            k: {"value": "required", "evidence": "L1"} for k in ("dial", "pulse")
        },
    }
    roles = {"m1": {"relation": ROLE}, "m2": {"relation": ROLE}}
    plans = c.distinct(
        {
            "m1": c.solve(data, [(ROLE, None)]),
            "m2": c.solve(data, [(ROLE, {"driver": "L1"})]),
        }
    )
    doc = {
        "data": data,
        "answers": answers,
        "previous": roles,
        "notes": [],
        "plans": plans,
        "spans": {"m1": ["L3"], "m2": ["L4"]},
    }
    assert plans["m2"]["status"] == "unique"
    a, b, notes = final.resolve(text, rows, doc, {})
    assert b["m2"]["relation"] == c.UNKNOWN
    assert "candidate" not in c.clauses.interpret(text, rows, a, b)
    assert "suspended" in notes[-1]
    plan = c.solve(data, [(ROLE, {})])
    doc["plans"] = dict.fromkeys(roles, plan)
    choice = next(n for n, o in plan["options"].items() if o == ROLE)
    replies = {k: {"choice": choice, "evidence": v[0]} for k, v in doc["spans"].items()}
    a, b, _ = final.resolve(text, rows, doc, replies)
    decision = c.clauses.interpret(text, rows, a, b)
    assert "candidate" not in decision
    assert "Repeated mechanism" in decision["issues"]


def test_retracting_a_mechanism_suspends_its_input_claim():
    from autoformalism.research import interpretation_decision as final

    doc = {"previous": {"m1": {"relation": ROLE}}, "spans": {"m1": ["L4"]}}
    claimed = {"inputs": {"dial": {"value": "required", "evidence": "L4"}}}
    final._recheck_claims(
        doc, claimed, {"m1": {"relation": {"kind": "no_requirement"}}}, []
    )
    assert claimed["inputs"]["dial"]["value"] == "unresolved"


def test_short_decisions_distinguish_missing_abstention_and_wrong_dismissal(tmp_path):
    from scripts import score_constraint_reader as run

    def trial(raw, reply=None):
        plan = c.short_plan(DATA, ["L4"], raw)
        return run.decide(
            {"data": DATA, "plan": plan, "evidence": ["L4"], "prior": raw}, reply
        )

    missing = trial(None)
    blank = trial({"relation": c.UNKNOWN})
    raw = {
        "relation": {
            "kind": "path",
            "driver": {"channel": "dial", "source": "L2"},
            "endpoint": {"channel": "volume", "source": "L1"},
        }
    }
    row = trial(raw)
    entry = next(k for k, v in row["plan"]["options"].items() if v == ROLE)
    answer = trial(raw, {"choice": entry, "evidence": "L4"})
    assert answer["modes"]["unique_only"]["accepted"] is False
    frozen = {
        "artifact_sha256": "receipt",
        "tasks": {"a": missing, "b": blank, "c": answer},
    }
    unknown = {"relation": c.UNKNOWN, "support": {}}
    label = {"relation": ROLE, "support": {"driver": ["L2"], "endpoint": ["L1"]}}
    labels = {"a": unknown, "b": unknown, "c": label}
    report = run.short_scores(tmp_path, frozen, labels)
    assert report == run.short_scores(tmp_path, frozen, labels)
    assert report["clarified"]["correct_abstention"] == 1
    assert report["clarified"]["supported"] == 2
    assert report["clarified"]["accepted"] == 1
    dismissal = answer["modes"]["first"] | {"relation": {"kind": "no_requirement"}}
    assert run.evaluate(dismissal, label)["wrong_dismissal"]
    assert not run.evaluate(dismissal, label)["wrong_positive"]
    with pytest.raises(ValueError):
        run.short_scores(tmp_path, frozen, labels | {"c": unknown})


def test_unseen_symbols_are_safely_escaped_in_probe_report(tmp_path):
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from scripts import report_constraint_reader as report
    from scripts import score_constraint_reader as run

    raw = {"relation": c.UNKNOWN}
    data = DATA | {"lines": DATA["lines"] | {"L4": "<script>alert(1)</script>"}}
    item = {
        "data": data,
        "evidence": ["L4"],
        "prior": raw,
        "plan": c.short_plan(data, ["L4"], raw),
    }
    folder = tmp_path / "results/archive"
    plan = sealed_write(tmp_path / "archive/questions.json", {"mapping": {}})
    frozen = sealed_write(
        folder / "short-decisions.json",
        {
            "sources": {"plan": plan["artifact_sha256"]},
            "tasks": {"example": run.decide(item, None)},
        },
    )
    run.short_scores(
        folder, frozen, {"example": {"relation": c.UNKNOWN, "support": {}}}
    )
    html = report._probes(tmp_path, "archive", "Examples")
    assert "&lt;script&gt;" in html and "<script>" not in html
    assert "0 follow-ups" in html


def test_policy_sign_retraction_keeps_unrelated_constraints():
    from autoformalism.research import interpretation_decision as final

    store = {"kind": "isolated_storage", "endpoint": "level"}
    doc = {"spans": {"m": ["L1"]}, "previous": {"m": {"relation": store}}}
    signs = {
        "level": {"value": "explicit", "evidence": "L1"},
        "other": {"value": "explicit", "evidence": "L3"},
    }
    answers = {"conditions": {"nonnegative": signs}}
    final._recheck_claims(doc, answers, {"m": {"relation": c.UNKNOWN}}, [])
    assert signs["level"]["value"] == "unresolved"
    assert signs["other"]["value"] == "explicit"
