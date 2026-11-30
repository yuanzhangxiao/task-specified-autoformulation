from copy import deepcopy

import pytest

from autoformalism.research.equilibrium_nomination import nominate_equations
from scripts.nominate_equilibrium_revisions import run


def packet(target="y", source="x"):
    graph = {
        target: {
            "kind": "relaxation",
            "nonnegative": True,
            "active": "modulated",
            "sources": [source, "constant", "unavailable"],
        },
        "aux": {"kind": "algebraic", "nonnegative": True},
    }
    flat = [10.0] * 7
    events = [
        {
            "trajectory_id": f"train_{j}",
            "time": list(range(7)),
            "rest": True,
            "observed": {
                target: flat if j == 0 else [10, 14, 10, 7, 10, 10, 10],
                source: [0 if j == 0 else 1, 0, 0, 0, 0, 0, 0],
                "constant": flat,
            },
            "predicted": {target: flat},
        }
        for j in range(2)
    ]
    return {"graph": graph, "events": events, "tolerances": {target: 0.5}}


@pytest.mark.parametrize(
    ("y", "x"), [("y", "x"), ("temperature", "inlet"), ("q_7", "q_3")]
)
def test_nomination_is_invariant_to_names_and_skips_unusable_sources(y, x):
    p = packet(y, x)
    result = nominate_equations(**p)
    local = result[y]
    assert local["evidence"]["needs_rise"] == ["train_1"]
    assert local["revisions"] == [
        {"kind": "pulse", "source": x, "direction": s} for s in (-1, 1)
    ]
    assert result["aux"]["eligible"] is False


def test_initialization_and_ongoing_source_permissions_are_distinct():
    p = packet()
    p["graph"]["y"].update(active="fixed", fixed_level=10.0, pulse_sources=[])
    result = nominate_equations(**p)["y"]
    assert result["evidence"]["needs_dip"] == ["train_1"]
    assert [r["kind"] for r in result["revisions"]] == ["modulated", "modulated"]
    p["events"][1]["predicted"]["y"] = [6] + [10] * 6
    assert nominate_equations(**p)["y"]["evidence"]["needs_dip"] == []


def test_declared_zero_floor_proposes_fixed_rest_only_after_measured_tail_error():
    p = packet()
    p["graph"]["y"]["active"] = "zero"
    for row in p["events"]:
        row["predicted"]["y"] = [10, 9, 8, 6, 4, 2, 1]
    assert nominate_equations(**p)["y"]["revisions"][0]["kind"] == "fixed"
    for row in p["events"]:
        row["rest"] = False
    assert not nominate_equations(**p)["y"]["eligible"]


def test_empty_nomination_on_explained_peak_or_post_intervention_evidence():
    p = packet()
    p["events"][1]["rest"] = False
    assert nominate_equations(**p)["y"]["revisions"] == []
    p["events"][1]["quiet_until"] = 4.0
    assert nominate_equations(**p)["y"]["revisions"]
    p["events"][1]["predicted"] = deepcopy(p["events"][1]["observed"])
    assert nominate_equations(**p)["y"]["revisions"] == []


def test_receipt_and_training_boundary(tmp_path):
    p = packet()
    path = tmp_path / "output.json"
    assert run(p, path) == run(p, path)
    p["events"][0]["trajectory_id"] = "val_000"
    with pytest.raises(ValueError, match="training events"):
        run(p, path)


def test_cli_returns_a_compiled_candidate_and_preserves_the_measured_initial(tmp_path):
    p = packet()
    p.pop("graph")
    p["candidate"] = {
        "candidate_id": "thermal_lag",
        "parent_candidate_id": None,
        "states": [{"name": "y", "kind": "observed"}],
        "equations": [{"lhs": "dy/dt", "rhs": "(x-y)/tau"}],
        "parameters": [{"name": "tau", "scope": "global", "role": "time_constant"}],
        "initial_conditions": [{"state": "y", "scope": "global", "expression": "y"}],
        "observation_mappings": [{"channel": "y", "expression": "y"}],
    }
    p["metadata"] = {
        "nonnegative_channels": ["y", "x"],
        "available_sources": ["x"],
        "initialization_sources": ["x"],
    }
    p["context"] = {
        "targets": ["y"],
        "external_inputs": ["x"],
        "fitted_initialization": True,
    }
    result = run(p, tmp_path / "compiled.json")
    assert len(result["candidates"]) == 2
    assert {r["status"] for r in result["candidates"]} == {"compiled"}
    for entry in result["candidates"]:
        child = entry["candidate"]
        assert child["parent_candidate_id"] == "thermal_lag"
        assert len(child["states"]) == 2
        assert child["initial_conditions"][0]["expression"] == "y"
    p["context"]["forbid_latent_states"] = True
    assert {r["status"] for r in run(p, tmp_path / "protected.json")["candidates"]} == {
        "inadmissible"
    }
