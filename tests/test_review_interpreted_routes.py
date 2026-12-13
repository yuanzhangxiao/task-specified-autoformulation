"""The post-lock audit must never consult held-out events to check an answer."""

from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import common_prompt, public_interpretation
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import review_interpreted_routes as review
from scripts import run_automatic_construction as base


def _case(pattern):
    (packet,) = base.PUBLIC.glob(pattern)
    train = base.events(packet, "train")
    return packet, common_prompt._roles(train), train


def _model(equations, observed, params, assignments=None, algebraic=()):
    sources = {
        k: sorted(RestrictedParser().parse(text, location=k).symbols - params.keys())
        for k, text in equations.items()
    }
    hidden = set(equations) - set(observed) - set(algebraic)
    graph = {
        "sources": sources,
        "variable_types": {
            k: "algebraic" if k in algebraic else "differential" for k in equations
        },
        "initializers": {
            k: {"mode": "observed_initial", "channel": k} for k in observed
        }
        | {k: {"mode": "value", "scope": "shared_training"} for k in hidden},
    }
    formula = solver.validate_formula(
        graph,
        {
            "equations": equations,
            "parameters": params,
            "initializers": dict.fromkeys(hidden, "0"),
        },
    )
    spec = {
        "graph": graph,
        "formula": formula,
        "evidence": {"assignments": assignments or []},
    }
    fit = {
        "graph_sha256": content_hash(graph),
        "formula_sha256": content_hash(formula),
        "parameters": params,
        "status": "fitted",
        "effective_sources": solver._effective_sources(graph, formula, params),
    }
    return spec, fit


def test_audit_raw_replies_all_release_profiles(monkeypatch):
    original = Path.open

    def public_only(path, *args, **kwargs):
        assert path.name not in {"val.json", "test.json", "scores.json"}
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", public_only)
    count = 0
    for p in base.PUBLIC.glob("*/proposer_prompt.txt"):
        packet = p.parent
        result = review.audit_reply(packet, {})
        assert result["status"] == "failed", result
        reply = result["expected"]
        schema = public_interpretation.request(
            p.read_text(), base.events(packet, "train")
        )["schema"]
        Draft202012Validator(schema).validate(reply)
        assert review.audit_reply(packet, reply)["status"] == "verified"
        reply["m1"]["kind"] = "unresolved"
        assert review.audit_reply(packet, reply)["reasons"] == ["m1.kind"]
        count += 1
    assert count == 28


def test_input_role_is_checked_separately_from_mechanism_endpoint():
    p, _, _ = _case("*dalla_man_t2_canonical*hard*")
    reply = review.audit_reply(p, {})["expected"]
    assert reply["m2"] == {
        "kind": "delayed_removal",
        "driver": "I",
        "stock": "Gp",
        "endpoint": "latent",
        "baseline": "Uii",
    }
    reply["inputs"]["insulin_pmol_per_kg_min"] = "unclear"
    assert review.audit_reply(p, reply)["reasons"] == ["inputs.insulin_pmol_per_kg_min"]


def test_memory_alone_does_not_cover_nonlinear_feedback():
    p, roles, rows = _case("*alien_device*hard*")
    spec, fit = _model({"v01": "k*u01"}, ["v01"], {"k": 1.0})
    result = review.audit(p, roles, spec, fit, rows)
    assert result["status"] == "unavailable"
    assert "nonlinear feedback" in result["limitations"][0]


def test_unsigned_direct_path_uses_fitted_edges(monkeypatch, tmp_path):
    p, roles, rows = _case("*anonymous_system_t1_canonical_obfuscated_easy*")
    roles["required_paths"] = []
    for k in (1.0, 0.0):
        spec, fit = _model({"v01": "k*u01"}, ["v01"], {"k": k})
        result = review.audit(p, roles, spec, fit, rows)
        assert result["status"] == ("verified" if k else "failed")
    with pytest.raises(ValueError, match="train"):
        review.audit(p, roles, spec, fit, [rows[0] | {"trajectory_id": "val_000"}])
    monkeypatch.setattr(review, "CONFIGS", tmp_path)
    assert review.audit(p, roles, spec, fit, rows)["status"] == "unavailable"
    with pytest.raises(ValueError, match="Frozen"):
        review.audit(p, roles, spec, fit | {"effective_sources": {}}, rows)


@pytest.mark.parametrize(
    ("named", "observed"), [(False, True), (False, False), (True, False)]
)
def test_delayed_removal(named, observed):
    who = "dalla_man" if named else "anonymous_system"
    tier = "easy" if observed else "hard"
    p, roles, rows = _case(f"*{who}_t2_canonical*{tier}*")
    driver = "meal_rate_g_per_min" if named else "u01"
    stock, reg = ("Gp", "I") if named else ("v01", "v02")
    rate = "U" if named else "v03" if observed else "autoRemoval"
    baseline = "Uii" if named else "v05" if observed else "v03"
    roles["required_paths"] = [
        {
            "source": driver,
            "target": stock,
            "kind": "path" if named else "delayed_path",
            "requirement_id": "r1",
        },
        {
            "source": reg,
            "target": rate if observed else stock,
            "kind": "delayed_path",
            "requirement_id": "r2",
        },
    ]
    eq = {
        reg: "-0.1*" + reg,
        stock: f"F-0.1*{stock}-sink*{rate}",
        "M": f"{reg}-M",
        "F": f"{driver}-F",
        rate: f"{baseline}+0.5*M",
    }
    assigned = [{"requirement_id": "r2", "memory_states": ["M"]}]
    if not named:
        assigned.append({"requirement_id": "r1", "memory_states": ["F"]})
    spec, fit = _model(eq, [stock, reg], {"sink": 1.0}, assigned, [rate])
    result = review.audit(p, roles, spec, fit, rows)
    assert result["status"] == "verified", result
    if not observed:
        assert result["removal"]["delayed_balance_gain"] < 0
        bad, wrong = _model(eq, [stock, reg], {"sink": -1.0}, assigned, [rate])
        assert review.audit(p, roles, bad, wrong, rows)["status"] == "failed"
        # The memory affects storage directly. Removal only sees that change
        # through storage, so this cannot establish a delayed removal role.
        bypass = eq | {stock: eq[stock] + "-M", rate: f"{baseline}+0.1*{stock}"}
        bad, wrong = _model(bypass, [stock, reg], {"sink": 1.0}, assigned, [rate])
        assert review.audit(p, roles, bad, wrong, rows)["status"] == "failed"
    spec["evidence"]["assignments"] = []
    assert review.audit(p, roles, spec, fit, rows)["status"] == "failed"


@pytest.mark.parametrize("noise", [0, 1])
def test_local_balance_rejects_upstream_levels_and_wrong_threshold(noise):
    p, roles, rows = _case(f"*detention_independent_noise{noise}_v1")
    for eq, status in [
        ("(inflow_down-k*max(h_down-crest_down,0))/area_down", "verified"),
        ("(inflow_down-k*max(h_down-crest_down,0)+inflow_up)/area_down", "failed"),
        ("(inflow_down-k*(h_down-crest_down))/area_down", "failed"),
    ]:
        spec, fit = _model({"h_down": eq}, ["h_down"], {"k": 1.0})
        result = review.audit(p, roles, spec, fit, rows)
        assert result["status"] == status, result
