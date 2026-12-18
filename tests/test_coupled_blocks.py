"""Exercise feedback-directed refit scopes on a synthetic meter and its display."""

import json
from copy import deepcopy

import pytest

from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.coupled_blocks import select
from autoformalism.staged_topology import content_hash


def _case(term="slope*((meter-2)/7)", **params):
    graph = {
        "variable_types": {
            "meter": "differential",
            "alarm": "differential",
            "display": "algebraic",
            "relay": "differential",
        },
        "sources": {
            "meter": ["drive", "meter"],
            "alarm": ["meter"],
            "display": ["meter", "relay"],
            "relay": ["drive"],
        },
        "initializers": {
            "meter": {"mode": "observed_initial", "channel": "meter"},
            "alarm": {"mode": "observed_initial", "channel": "alarm"},
            "relay": {"mode": "value", "scope": "shared_training"},
        },
    }
    formula = {
        "equations": {
            "meter": "(inlet+common)*drive - decay*meter + seed",
            "alarm": "threshold*meter",
            "display": f"common + 3*(base + abs(other)*relay + ({term}))",
            "relay": "coupling*drive",
        },
        "initializers": {"relay": "seed"},
        "parameters": dict.fromkeys(
            [
                "inlet",
                "decay",
                "common",
                "seed",
                "threshold",
                "base",
                "other",
                "slope",
                "coupling",
            ],
            1.0,
        )
        | params,
    }
    formula = solver.validate_formula(graph, formula)
    fit = {
        "status": "fitted",
        "parameters": dict(formula["parameters"]),
        "formula_sha256": content_hash(formula),
        "graph_sha256": content_hash(graph),
        "effective_sources": solver._effective_sources(
            graph, formula, formula["parameters"]
        ),
        "scales": dict.fromkeys(["alarm", "display", "meter"], 1.0),
    }
    advice = {
        "diagnostic_only": True,
        "training_only": True,
        "change_locked_decision": False,
        "causal_attribution": False,
        "action": "continue_fitting",
        "focus": {"target": "meter"},
        "paths": {
            "substitutions": [
                {
                    "source": "meter",
                    "target": n,
                    "joint_review": n == "display",
                    "change_rmse": "higher_error",
                }
                for n in ("display", "alarm")
            ]
        },
    }
    return {"graph": graph, "formula": formula}, fit, list(fit["parameters"]), advice


def test_exclusive_parameters_only_and_invariant_to_free_order():
    spec, fit, free, advice = _case()
    free.remove("decay")
    inputs = spec, fit, free, advice
    before = deepcopy(inputs)
    result = select(*inputs)
    assert inputs == before
    assert result == select(spec, fit, free[::-1], advice)
    assert result["status"] == "selected"
    assert result["source"] == "meter"
    assert result["receivers"] == ["display"]
    assert result["blocks"] == {
        "source": ["inlet"],
        "receiver": ["base", "other", "slope"],
        "term": ["inlet", "slope"],
        "coupled": ["base", "inlet", "other", "slope"],
    }
    assert result["metadata"]["shared_or_initial"] == ["common", "seed"]
    assert result["metadata"]["fixed"] == ["decay"]
    json.dumps(result, allow_nan=False)


def test_multiple_receivers_are_reviewed_together_without_a_single_term():
    spec, fit, free, advice = _case()
    advice["paths"]["substitutions"][1]["joint_review"] = True
    result = select(spec, fit, free, advice)
    assert result["receivers"] == ["alarm", "display"]
    assert result["blocks"]["receiver"] == ["base", "other", "slope", "threshold"]
    assert "term" not in result["blocks"]


@pytest.mark.parametrize(
    "term,expected",
    [
        ("-outer * (slope*meter)", ["outer", "slope"]),
        ("outer * (1+slope*meter+relay)", ["slope"]),
        ("outer*sigmoid(slope*meter)", ["outer", "slope"]),
        ("outer*meter + slope*meter**2", []),
        ("outer*meter*relay+slope", []),
        ("outer*max(0, slope*meter + relay)", []),
        ("outer*(slope*meter+slope*relay)", []),
    ],
)
def test_scales_mixed_effects_and_ambiguous_terms(term, expected):
    result = select(*_case(term, outer=1.0))
    assert result["status"] == "selected"
    assert result["metadata"]["isolated"] == expected
    assert ("term" in result["blocks"]) == bool(expected)


def test_fixed_slope_only_disables_term_arm_and_unsupported_source_withholds():
    spec, fit, free, advice = _case()
    free.remove("slope")
    result = select(spec, fit, free, advice)
    assert "term" not in result["blocks"]
    assert result["blocks"]["receiver"] == ["base", "other"]
    result = select(spec, fit, ["base", "common", "seed"], advice)
    assert result["status"] == "withheld"
    assert result["blocks"] == {}


def test_effective_edge_required_even_with_declared_source():
    spec, fit, free, advice = _case(slope=0.0)
    assert fit["effective_sources"]["display"] == ["relay"]
    result = select(spec, fit, free, advice)
    assert result["status"] == "withheld"
    assert "inactive" in result["reason"]


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "outside_training",
        "unknown_action",
        "unreviewed",
        "wrong_target",
        "duplicate",
        "wrong_direction",
        "stale",
        "inactive",
        "duplicate_free",
        "unknown_free",
        "unsafe",
        "ambiguous",
        "nonfinite",
    ],
)
def test_incomplete_untrusted_or_mismatched_diagnostics_withhold(problem):
    spec, fit, free, advice = _case()
    edges = advice["paths"]["substitutions"]
    match problem:
        case "missing":
            del advice["paths"]
        case "unknown_action":
            advice["action"] = "auto_replace"
        case "outside_training":
            advice["training_only"] = False
        case "unreviewed":
            edges[0]["joint_review"] = False
        case "wrong_target":
            edges[0]["target"] = "relay"
        case "duplicate":
            edges.append(edges[0])
        case "wrong_direction":
            edges[0]["change_rmse"] = "lower_error"
        case "stale":
            fit["graph_sha256"] = ""
        case "inactive":
            fit["parameters"]["slope"] = 0.0
        case "duplicate_free":
            free.append("slope")
        case "unknown_free":
            free.append("missing")
        case "unsafe":
            spec["formula"]["equations"]["display"] = "arbitrary(meter)"
        case "ambiguous":
            edges[1].update(source="display", joint_review=True)
        case "nonfinite":
            fit["parameters"]["other"] = float("nan")
    result = select(spec, fit, free, advice)
    assert result["status"] == "withheld" and result["reason"]
    assert result["blocks"] == {}
