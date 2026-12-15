"""Freeze the comparison before any model sees scores for a proposed equation."""

import json

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from scripts import compare_readout_transfer as compare
from scripts import readout_transfer_prompts as prompts
from scripts import readout_transfer_screen as screen


def example():
    return {
        "signals": ["Gp", "Gt"],
        "deterministic": prompts.deterministic(
            [["Gt"], [screen.d.LAG, "Gp"], [screen.d.LAG, "Gt"]]
        ),
    }


def response(*terms):
    return {
        "critique": "Check curvature.",
        **{
            k: {
                "terms": t,
                "rationale": "reason",
                "prediction": "observable",
                "protect": "guard",
            }
            for k, t in zip(prompts.SLOTS, terms, strict=True)
        },
    }


def test_deterministic_factors():
    assert example()["deterministic"] == [
        ["Gt*Gt", "H*Gp", "H*Gt"],
        ["Gt", "H*Gp*Gp", "H*Gt"],
        ["Gt", "H*Gp", "H*Gt*Gt"],
    ]
    assert prompts.deterministic([[screen.d.LAG, "Gp"]]) == [["H*Gp*Gp"], ["H*Gp*H"]]


def test_invalid_old_duplicate_and_shared_are_charged():
    parent = example()
    answer = response(["Gt**2", "Gt*H", "Gp*H"], ["H*Gp", "H*Gt", "Gt*Gt"], ["Gp*H"])
    validator = Draft202012Validator(prompts.schema())
    assert validator.is_valid(answer)
    assert not validator.is_valid(answer | {"extra": "field"})
    unique, slots = compare.register(parent, answer)
    assert len(unique) == 3
    assert [x["status"] for x in slots["gpt_oss"]] == [
        "novel",
        "duplicate",
        "already_searched",
    ]
    assert slots["gpt_oss"][0]["reused"]
    assert slots["gpt_oss"][0]["key"] == slots["deterministic"][0]["key"]
    unique, slots = compare.register(
        parent, response(["new(H)"], ["Gt"], ["tanh(Gt*H)"])
    )
    assert len(unique) == 4
    assert [x["status"] for x in slots["gpt_oss"]] == ["invalid", "invalid", "novel"]


def test_no_retry_and_incomplete_receipts(tmp_path, monkeypatch):
    parent = example() | {"request": "e00", "deterministic": [["H**2"]]}
    _, slots = compare.register(parent, None)
    assert sum(x["status"] == "unused" for x in slots["deterministic"]) == 2
    assert all(x["status"] == "no_valid_reply" for x in slots["gpt_oss"])
    monkeypatch.setattr(
        prompts.api, "audit", lambda root: {"e00": {"status": "reserved"}}
    )
    with pytest.raises(ValueError, match="Incomplete"):
        compare._receipts(tmp_path, {"parents": {"D": parent}})


def test_scores_reject_missing_replay_or_initial_margin():
    row = {
        "curves": [{}],
        "issues": ["direction"],
        "sign": {"status": "unresolved"},
        "per_target": {"U": 0.12},
        "initial": {"pairs": 21, "margin_misses": 0},
        "infusion": {},
        "upstream_gap": 0,
        "nmse": 0.5,
    }
    starts = {"retained": row}
    assert compare.performance(["H"], starts)["worst"] is None
    starts["slower"] = row | {"per_target": {"U": 0.2}}
    assert compare.performance(["H"], starts)["worst"] == 0.2
    starts["slower"]["initial"] = {"pairs": 21, "margin_misses": 1}
    assert compare.performance(["H"], starts)["worst"] is None
    starts["slower"] = row | {"issues": ["event"]}
    assert compare.performance(["H"], starts)["worst"] is None


def test_selection_is_matched_not_best_single_start():
    ledger = [{"status": "novel", "key": "support0"}]
    results = {
        "anchor": {"worst": 0.1, "terms": ["H", "Gp"]},
        "support0": {"worst": 0.1, "terms": ["H", "Gt*Gt"], "attempts": 50},
    }
    assert compare.select(results, ledger)["selected"] == "anchor"
    results["support0"].update(worst=0.104, terms=["H**2"])
    assert compare.select(results, ledger)["selected"] == "support0"
    results["support0"]["worst"] = 0.106
    assert compare.select(results, ledger)["selected"] == "anchor"
    results["support0"]["attempts"] = 151
    with pytest.raises(ValueError, match="allowance"):
        compare.select(results, ledger)


def test_prompt_contains_only_the_matching_observations(monkeypatch):
    contract = {
        "descriptions": {k: k for k in ("Gp", "U", "I", "Uii")},
        "requirements": [{"text": "delayed insulin action"}],
    }
    table = {
        "scales": {"Gp": 10, screen.d.LAG: 1},
        "ids": ["train_003"],
        "initial": 0.5,
        "ordered": {
            "key": {
                "terms": [[screen.d.LAG, "Gp"]],
                "tau": 1.0,
                "nmse": 0.1,
                "per_event": [0.1],
                "gains": [0, 1],
            }
        },
    }
    curve = {
        "trajectory_id": "train_003",
        "time": [0, 1, 2, 3],
        "observed": {"U": [2, 3, 3.1, 4]},
        "predicted": {"U": [2.1, 2.9, 4.1, 4]},
    }

    class Context:
        offset = "Uii"

    monkeypatch.setattr(
        screen, "branch", lambda case, shot: ((None, {}, [], []), Context())
    )
    data = {"Uii": np.ones(4), "Gp": np.full(4, 30), screen.d.LAG: np.ones(4)}
    monkeypatch.setattr(screen.d, "_simulations", lambda *a: iter([(1, data)]))
    starts = {k: {"curves": [curve]} for k in screen.f.STARTS}
    parent = {"common": {"key": "key", "starts": starts}}
    packet = prompts.packet(((contract,),), starts, parent, [table, table])
    context = json.loads(packet["messages"][-1]["content"])
    assert context["current_terms"] == ["H*Gp"]
    assert context["fits"][1]["events"][0]["samples"][1] == [2, 3.1, 4.1, 1, 3, 1]
    table["ids"] = ["train_004"]
    with pytest.raises(ValueError, match="Unmatched"):
        prompts.packet(((contract,),), starts, parent, [table, table])


def test_roster_and_equations_bound_across_starts():
    ledger = {"a": [{"key": "support0", "status": "novel"}]}
    common = {"key": "responseLag", "starts": {}}
    trials = {"retained": {"support0": {"terms": ["H"]}}, "slower": {}}
    with pytest.raises(ValueError, match="rosters"):
        compare.compare(common, ledger, trials)
    trials["slower"]["support0"] = {"terms": ["H**2"]}
    with pytest.raises(ValueError, match="Different terms"):
        compare.compare(common, ledger, trials)


def test_missing_inference_never_reported_as_tie(tmp_path):
    from scripts import plot_readout_transfer as plot

    ledger = compare.register(example(), None)[1]["gpt_oss"]
    row = {
        "candidates": {"anchor": {"worst": 0.1}},
        "automatic_trigger": False,
        "upstream_issues": ["unsettled"],
        "arms": {"gpt_oss": {"slots": ledger, "selected": "anchor", "attempts": 0}},
    }
    report = plot.evidence(tmp_path, "name", {}, row)["arms"]["gpt_oss"]
    assert report["status"] == "missing_response"
    assert report["best_new_worst"] is None
    assert report["policy_fallback_or_choice"] == "anchor"


def test_report_shows_individual_regression():
    from scripts import plot_readout_transfer as plot

    base = {"event_targets": {"train_a": {"U": 1}, "train_b": {"U": 6}}}
    child = {"event_targets": {"train_a": {"U": 2}, "train_b": {"U": 3}}}
    assert plot.event_changes(base, child) == {"train_a": 1, "train_b": -3}
    child["event_targets"].pop("train_b")
    with pytest.raises(ValueError, match="training roster"):
        plot.event_changes(base, child)
