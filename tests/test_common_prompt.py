"""Only the stated channels and relations may determine the interpreted contract."""

import json
from pathlib import Path

import pytest

from autoformalism.research.common_prompt import interpret
from scripts.run_automatic_construction import PUBLIC, TASKS, events


def _example(task):
    packet = PUBLIC / TASKS[task]
    return (packet / "proposer_prompt.txt").read_text(), events(packet, "train")


def _rename(text, rows, names):
    for old, new in names.items():
        text = text.replace(f"{old}(t)", f"{new}(t)").replace(f"`{old}`", f"`{new}`")
    for row in rows:
        for key in ("inputs", "targets", "auxiliaries", "covariates"):
            row[key] = {names.get(n, n): None for n in row[key]}
    return text, rows


@pytest.mark.parametrize("task", TASKS)
def test_only_prompt_and_training_column_names(task, monkeypatch):
    prompt, rows = _example(task)

    def reject(*args, **kwargs):
        pytest.fail("Opened a file during interpretation")

    monkeypatch.setattr(Path, "open", reject)
    contract = interpret(prompt, rows)
    assert "benchmark_id" not in contract
    assert contract["input_evidence"] in prompt
    assert contract["requirements"] and contract["assumptions"]
    assert set(contract["required_inputs"]) == set(rows[0]["inputs"])
    assert set(contract["target_domains"]) == set(rows[0]["targets"])
    names = set().union(
        *(rows[0][k] for k in ("inputs", "targets", "auxiliaries", "covariates"))
    )
    assert set(contract["units"]) == set(contract["descriptions"]) == names
    assert json.loads(json.dumps(contract)) == contract
    # Empty all values, reverse event order and swap the order of the inputs.
    _, columns = _rename(prompt, rows[::-1], {})
    for row in columns:
        row["inputs"] = dict(reversed(row["inputs"].items()))
    assert interpret(prompt, columns) == contract


def test_input_obligation_has_no_invented_endpoint():
    prompt, rows = _example("t2-easy")
    names = {
        "I": "plasma_signal",
        "U": "total_rate",
        "Uii": "component",
        "Gp": "cargo",
        "insulin_pmol_per_kg_min": "intervention",
        "meal_rate_g_per_min": "meal_supply",
    }
    contract = interpret(*_rename(prompt, rows, names))
    assert contract["balance"] is None and contract["thermal"] is None
    assert contract["required_inputs"] == ["meal_supply", "intervention"]
    assert [
        (p["source"], p["target"], p["kind"]) for p in contract["required_paths"]
    ] == [
        ("meal_supply", "cargo", "path"),
        ("plasma_signal", "total_rate", "delayed_path"),
        ("component", "total_rate", "path"),
    ]
    assert contract["initialization_mode"] == "shared_causal_initialization"


def test_plain_noun_cannot_be_promoted_to_a_competing_channel_reference():
    prompt, rows = _example("t2-easy")
    with pytest.raises(ValueError, match="Ambiguous bare channel"):
        interpret(*_rename(prompt, rows, {"I": "plasma"}))


@pytest.mark.parametrize("task", ["cstr-easy", "cstr-hard"])
def test_identify_transport_roles_in_renamed_channels(task):
    prompt, rows = _example(task)
    prompt = prompt.replace("feed", "inlet").replace("jacket", "shell")
    names = {
        "T": "state",
        "C": "reading",
        "Tj": "sensor",
        "Cf": "u1",
        "Tjf": "u2",
        "Tf": "u3",
    }
    contract = interpret(*_rename(prompt, rows, names))
    assert contract["thermal"] == {
        "target": "state",
        "transport": "u3",
        "jacket": "u2",
        "reaction": "u1",
        "jacket_aux": "sensor" if task == "cstr-easy" else None,
        "reaction_aux": "reading" if task == "cstr-easy" else None,
    }
    assert contract["balance"] is None
    assert contract["initialization_mode"] == "common_hidden_preparation"


def test_transfer_is_bound_by_location_and_quantity_not_list_order():
    prompt, rows = _example("basin")
    prompt = prompt.replace("`area_up` and\n`area_down`", "`area_down` and `area_up`")
    names = {
        "area_down": "surface_downstream",
        "area_up": "surface_upstream",
        "inflow_up": "a_up",
        "inflow_down": "b_down",
        "h_down": "level_down",
        "initial_up": "start_up",
        "warning_depth": "limit",
        "crest_down": "lip_down",
        "crest_up": "lip_up",
    }
    result = interpret(*_rename(prompt, rows, names))
    assert result["thermal"] is None
    assert result["balance"] == {
        "source": {
            "level": "level_up",
            "inflow": "a_up",
            "area": "surface_upstream",
            "threshold": "lip_up",
            "initial": "start_up",
        },
        "sink": {
            "level": "level_down",
            "inflow": "b_down",
            "area": "surface_downstream",
            "threshold": "lip_down",
            "initial": "level_down",
        },
        "warning": "limit",
    }


@pytest.mark.parametrize(
    ("task", "before", "after"),
    [
        ("basin", "does not submerge", "may submerge"),
        ("basin", "enters\n  downstream", "enters\n  upstream"),
        ("basin", "nonnegative stored water", "signed stored water"),
        ("basin", "linearly interpolated", "held fixed"),
        ("t2-easy", "regulates", "may be related to"),
        ("t2-easy", "Use these supplied inputs", "Optionally use inputs"),
        ("cstr-hard", "heat generation", "heat absorption"),
        ("cstr-hard", "same reproducible", "different"),
        ("cstr-easy", "jacket-feed temperature input", "feed temperature input"),
        ("cstr-easy", "jacket temperature [unit: K]", "jacket temperature [unit: m]"),
    ],
)
def test_unsupportable_meaning_changes_fail_closed(task, before, after):
    prompt, rows = _example(task)
    assert before in prompt
    with pytest.raises(ValueError):
        interpret(prompt.replace(before, after), rows)


def test_ambiguous_positions_and_split_mixing_are_rejected():
    prompt, rows = _example("basin")
    with pytest.raises(ValueError, match="Ambiguous location"):
        interpret(*_rename(prompt, rows, {"area_up": "surface_1"}))
    with pytest.raises(ValueError, match="roles differ"):
        interpret(prompt, [rows[0], rows[1] | {"inputs": {}}])
    with pytest.raises(ValueError, match="training"):
        interpret(prompt, [rows[0] | {"trajectory_id": "val_001"}])
    with pytest.raises(ValueError, match="training"):
        interpret(prompt, [])
