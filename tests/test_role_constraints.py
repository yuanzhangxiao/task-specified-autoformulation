"""Test the role grammar on invented tasks and on frozen public instructions."""

import re
from pathlib import Path

import pytest

from autoformalism.research import role_constraints as roles
from scripts import run_automatic_construction as runner

TEXT = """The primary objective is to recover the following task-required mechanisms:
- a causal delayed pathway associated with force(t) and the primary target amount(t).
- a delayed regulator-dependent removal pathway associated with activity(t).

Target channels:
- activity(t): regulatory quantity
- amount(t): primary stored quantity
- release(t): removal-rate target
Supplied auxiliaries:
- floor_rate(t): baseline-removal-like rate
Declared external inputs:
- signal(t): external forcing
- force(t): a pulse
Use these supplied inputs in continuous-time equations.
"""


def _columns(text=TEXT):
    names = {}
    for line in text.splitlines():
        if line.endswith(":"):
            section = line
        elif hit := re.match(r"^- (\w+)\(t\): ", line):
            names.setdefault(section, {})[hit[1]] = []
    return [
        {
            "trajectory_id": "train_123",
            "inputs": names["Declared external inputs:"],
            "targets": names["Target channels:"],
            "auxiliaries": names["Supplied auxiliaries:"],
            "covariates": {},
        }
    ]


@pytest.mark.parametrize("measured", [True, False])
def test_external_input_has_no_invented_destination(measured, monkeypatch):
    text = TEXT if measured else TEXT.replace("- release(t): removal-rate target", "")
    rows = _columns(text)
    monkeypatch.setattr(Path, "open", lambda *_: pytest.fail("Read a mapping"))
    raw, contract = roles.interpret(text, rows)
    assert raw["m2"]["endpoint"] == ("release" if measured else "latent")
    assert raw["m2"]["driver"] == "activity"
    assert raw["m2"]["stock"] == "amount"
    assert contract["required_inputs"] == ["force", "signal"]
    assert all(p["source"] != "signal" for p in contract["required_paths"])
    assert bool(contract["removal"]) != measured
    assert "optional" in contract["assumptions"][-1]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("- floor_rate(t):", "- extra(t): baseline rate\n- floor_rate(t):"),
        ("- amount(t):", "- extra(t): primary storage\n- amount(t):"),
        ("- release(t):", "- extra(t): removal rate\n- release(t):"),
        ("with activity(t)", "with amount(t)"),
        ("with activity(t)", "with signal(t)"),
        ("with activity(t)", "with unknown(t)"),
        ("with force(t)", "with unknown(t)"),
        ("causal delayed pathway", "causal nonlinear feedback pathway"),
        ("Use these supplied", "Do not use signal(t). Use these supplied"),
        ("Use these supplied", "Consider these supplied"),
    ],
)
def test_unbound_contradictory_or_ambiguous_roles_fail_closed(old, new):
    text = TEXT.replace(old, new)
    with pytest.raises(ValueError):
        roles.interpret(text, _columns(text))


def _storage():
    text = """Predict tank level `level_red` from local supply `flow_red`.
A disconnected tank receives `flow_green`. No transfer is allowed.
Model a nonnegative level and threshold outlet. The initial value is available.
Covariates are `area_green`, `area_red`, `threshold_green`, `threshold_red`."""
    row = {
        "trajectory_id": "train_x",
        "targets": {"level_red": []},
        "inputs": {"flow_green": [], "flow_red": []},
        "auxiliaries": {},
        "covariates": dict.fromkeys(
            ["area_green", "area_red", "threshold_green", "threshold_red"], 1
        ),
    }
    return text, row


def test_location_binding_abstains_on_duplicates_or_unrelated_names():
    text, row = _storage()
    answer, contract = roles.interpret(text, [row])
    assert answer["m1"]["area"] == "area_red"
    assert answer["m1"]["threshold"] == "threshold_red"
    assert answer["initialization"] == "observed"
    assert contract["required_inputs"] == ["flow_red"]
    with pytest.raises(ValueError):
        roles.interpret(text.replace("disconnected", "connected"), [row])
    with pytest.raises(ValueError):
        roles.interpret(text.replace("No transfer", "Include a transfer"), [row])
    row["covariates"]["other_area_red"] = 2
    with pytest.raises(ValueError, match="area"):
        roles.interpret(text + " Also `other_area_red`.", [row])
    with pytest.raises(ValueError, match="area"):
        row["covariates"] = {"threshold_red": 1, "area_green": 2}
        roles.interpret(text, [row])


def test_prompt_with_named_unmeasured_loss_and_changed_symbols():
    packet = next(runner.PUBLIC.glob("*dalla_man_t2_canonical*hard*"))
    text = (packet / "proposer_prompt.txt").read_text()
    rows = runner.events(packet, "train")
    mapping = {"Gp": "quantity", "I": "control", "U": "sink", "Uii": "offset"}
    for old, new in mapping.items():
        text = text.replace(old + "(t)", new + "(t)")
    for r in rows:
        for k in ("auxiliaries", "targets", "inputs"):
            r[k] = {mapping.get(n, n): None for n in reversed(r[k])}
    answer, contract = roles.interpret(text, rows)
    assert answer["m1"]["kind"] == "path"
    assert contract["removal"] == {
        "driver": "control",
        "stock": "quantity",
        "baseline": "offset",
        "name": "sink",
        "id": "path_2",
    }
    with pytest.raises(ValueError, match="training"):
        roles.interpret(text, [rows[0] | {"trajectory_id": "val_bad"}])
