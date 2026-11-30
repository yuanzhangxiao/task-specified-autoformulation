"""Exercise direct archived-model intake without trusting proposer expressions."""

import json

import pytest

from autoformalism.expressions import ModelValidationError
from autoformalism.research.equilibrium_graph import graph_from_candidate
from scripts import audit_equilibrium_family_portability as portability
from scripts.nominate_equilibrium_revisions import run


def parent(target="y", source="u"):
    return {
        "candidate_id": "fixture",
        "parent_candidate_id": None,
        "states": [{"name": target, "kind": "observed"}],
        "parameters": [{"name": "lag", "scope": "global", "role": "time_constant"}],
        "equations": [
            {"lhs": f"d({target})/dt", "rhs": f"({source}-{target})/lag"},
            {"lhs": "readout", "rhs": f"2*{target}"},
        ],
        "observation_mappings": [{"channel": target, "expression": target}],
    }


@pytest.mark.parametrize(("target", "source"), [("y", "u"), ("z7", "inlet")])
def test_types_declared_dependencies_and_rename(target, source):
    m = parent(target, source)
    g = graph_from_candidate(
        m,
        nonnegative_channels=[target, source],
        available_sources=[source, "unrelated"],
    )
    assert g[target] == {
        "kind": "relaxation",
        "variable_kind": "observed",
        "active": "zero",
        "time_constant": "lag",
        "nonnegative": True,
        "sources": [source],
        "pulse_sources": [],
        "dependencies": sorted([target, source]),
    }
    assert g["readout"]["kind"] == "algebraic"
    assert g["readout"]["dependencies"] == [target]


@pytest.mark.parametrize(
    ("rhs", "domain", "allowed", "signs"),
    [
        ("(y-u)/lag", "time_constant", ["u"], ["y", "u"]),
        ("(u-y)/lag", "coefficient", ["u"], ["y", "u"]),
        ("(u-y)/lag", "nonnegative_coefficient", ["u"], ["y", "u"]),
        ("(u-y)/lag", "time_constant", [], ["y", "u"]),
        ("(u-y)/lag", "time_constant", ["u"], ["y"]),
        ("(u-y)/lag", "time_constant", ["u"], ["u"]),
        ("(y-y)/lag", "time_constant", ["y"], ["y"]),
        ("(u-y)/lag + u", "time_constant", ["u"], ["y", "u"]),
    ],
)
def test_only_declared_positive_lag_qualifies(rhs, domain, allowed, signs):
    m = parent()
    m["parameters"][0]["role"] = domain
    m["equations"][0]["rhs"] = rhs
    g = graph_from_candidate(m, nonnegative_channels=signs, available_sources=allowed)
    assert g["y"]["kind"] == "differential"


def test_conservation_and_restricted_expression_grammar():
    m = parent()
    meta = {"nonnegative_channels": ["y", "u"], "available_sources": ["u"]}
    assert (
        graph_from_candidate(m, **meta, protected_states=["y"])["y"]["kind"]
        == "protected"
    )
    m["constraints"] = [{"subject": "y", "kind": "conservation"}]
    assert graph_from_candidate(m, **meta)["y"]["kind"] == "protected"
    m["equations"][0]["rhs"] = "__import__('os').system('touch should_never_exist')"
    with pytest.raises(ModelValidationError):
        graph_from_candidate(m, **meta)


def test_archived_cli_permissions_gate_initial_pulses(tmp_path):
    m = parent()
    flat = [10.0] * 7
    events = [
        {
            "trajectory_id": f"train_{j}",
            "time": list(range(7)),
            "rest": True,
            "observed": {
                "y": flat if j == 0 else [10, 14, 10, 7, 10, 10, 10],
                "u": [0 if j == 0 else 1, 0, 0, 0, 0, 0, 0],
            },
            "predicted": {"y": flat},
        }
        for j in range(2)
    ]
    p = {
        "candidate": m,
        "metadata": {"available_sources": ["u"], "nonnegative_channels": ["u", "y"]},
        "events": events,
        "tolerances": {"y": 0.5},
    }
    assert run(p, tmp_path / "no.json")["targets"]["y"]["revisions"] == []
    p["metadata"]["initialization_sources"] = ["u"]
    assert run(p, tmp_path / "yes.json")["targets"]["y"]["revisions"] == [
        {"kind": "pulse", "source": "u", "direction": d} for d in (-1, 1)
    ]
    with pytest.raises(ValueError, match="exactly one"):
        run(p | {"graph": {}}, tmp_path / "bad.json")
    with pytest.raises(ValueError, match="metadata"):
        run({"candidate": m, "events": events}, tmp_path / "bad.json")
    with pytest.raises(ValueError, match="metadata"):
        run({"graph": {}, "metadata": {}, "events": events}, tmp_path / "bad.json")


def test_frozen_reactor_target_is_derived_from_archived_equation():
    # The exact archived schema is additionally replayed by the offline CLI
    # smoke when the large, untracked archive exists in the local checkout.
    if not portability.ARCHIVE.exists():
        pytest.skip("Local CSTR experiment archive unavailable")
    archive = json.loads(portability.ARCHIVE.read_text())
    model = next(
        r["candidate"]
        for r in archive["rows"]
        if r.get("model_sha256") == portability.MODEL
    )
    g = graph_from_candidate(
        model, nonnegative_channels=["Tj", "Tjf"], available_sources=["Cf", "Tf", "Tjf"]
    )
    assert (g["Tj"]["kind"], g["Tj"]["sources"], g["Tj"]["time_constant"]) == (
        "relaxation",
        ["Tjf"],
        "par_004",
    )
    assert g["T"]["kind"] == "differential"


@pytest.mark.parametrize("drive", ["max(3.5,u)", "max(u,3.5)"])
def test_matching_existing_fixed_floor_for_graph_and_materialization(drive):
    from autoformalism.research.equilibrium_graph import Relaxation, parse_relaxation

    rhs = f"({drive}-y)/lag"
    assert parse_relaxation(rhs, "y") == Relaxation("u", "lag", 3.5)
    m = parent()
    m["equations"][0]["rhs"] = rhs
    meta = {"nonnegative_channels": ["y", "u"], "available_sources": ["u"]}
    slot = graph_from_candidate(m, **meta)["y"]
    assert (slot["kind"], slot["active"], slot["fixed_level"]) == (
        "relaxation",
        "fixed",
        3.5,
    )
    for alternate in ("max(-5,u)", "max(3,2,u)", "max(3,u+1)", "max(b,u)"):
        assert parse_relaxation(f"({alternate}-y)/lag", "y") is None
