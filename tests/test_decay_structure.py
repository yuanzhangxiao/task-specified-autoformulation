"""Sign and isolation checks for the shared two-rate proof."""

from copy import deepcopy

import pytest

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research.decay_structure import recognize


def _model(y="-exp(r)*(y-1)+z+v", z="-exp(s)*z+w+v"):
    eq = {"y": y, "z": z, "down": "max(y,z)"}
    names = {
        k: RestrictedParser().parse(rhs, location=k).symbols for k, rhs in eq.items()
    }
    params = {"r", "s"} & set().union(*names.values())
    return {
        "graph": {
            "variable_types": {
                "y": "differential",
                "z": "differential",
                "down": "algebraic",
            },
            "sources": {k: sorted(v - params) for k, v in names.items()},
            "initializers": {
                "y": {"mode": "observed_initial", "channel": "y"},
                "z": {"mode": "value", "scope": "shared_training"},
            },
        },
        "formula": {
            "equations": eq,
            "initializers": {"z": "bias"},
            "parameters": dict.fromkeys(params | {"bias"}, 3.0),
        },
    }


def test_shared_rates_with_downstream_nonlinearity_and_signed_gains():
    model = _model("1-exp(r)*(y-32)+s*(v-2)+z+b", "r*w-exp(s)*z+s*v")
    frozen = deepcopy(model)
    result = recognize(model, "y")
    assert model == frozen
    assert result == {
        "target": "y",
        "memory": "z",
        "forcing": ["b", "v", "w"],
        "target_forcing": ["b", "v"],
        "memory_forcing": ["v", "w"],
        "initial_reads": ["y"],
    }
    model["formula"]["parameters"].update(r=-15.0, s=-5.0)
    assert recognize(model, "y") == result
    assert recognize(model, "z") is None
    assert recognize(model, "down") is None


def test_transitive_initializer_map_needs_all_underlying_raw_measurements():
    model = _model()
    g, f = model["graph"], model["formula"]
    g["variable_types"]["filter"] = "differential"
    g["sources"]["filter"] = ["z"]
    f["equations"]["filter"] = "z"
    g["initializers"]["filter"] = {
        "mode": "map",
        "public_initials": ["aux"],
        "state_initials": ["y"],
    }
    g["initializers"]["z"] = {
        "mode": "map",
        "public_initials": ["w"],
        "state_initials": ["filter"],
    }
    f["initializers"] = {
        "z": "tanh(w+state0_filter+bias)",
        "filter": "aux*state0_y",
    }
    assert recognize(model, "y")["initial_reads"] == ["aux", "w", "y"]
    g["initializers"]["filter"]["scope"] = "per_trajectory"
    with pytest.raises(ValueError, match="shared"):
        recognize(model, "y")


def test_renamed_channels_and_distinct_initial_readouts():
    model = {
        "graph": {
            "variable_types": {"A2": "differential", "X": "differential"},
            "sources": {"A2": ["A2", "X"], "X": ["X", "p", "q"]},
            "initializers": {
                "A2": {"mode": "observed_initial", "channel": "A2"},
                "X": {"mode": "observed_initial", "channel": "sensor"},
            },
        },
        "formula": {
            "equations": {"A2": "X-2*A2", "X": "p+q-2*X"},
            "initializers": {},
            "parameters": {},
        },
    }
    result = recognize(model, "A2")
    assert result["memory"] == "X"
    assert result["target_forcing"] == []
    assert result["forcing"] == result["memory_forcing"] == ["p", "q"]
    assert result["initial_reads"] == ["A2", "sensor"]


@pytest.mark.parametrize(
    "rhs",
    [
        "exp(r)/20*(s+w+v-z)",
        "((s-3)*w+abs(r)*v-z)/exp(s)",
        "-softplus(r)*z-3*z+w+v",
        "-(0.01+s**2)*z+w+v",
        "-max(abs(r),1e-4)*z+w+v",
        "z/(-4)+w+v",
    ],
)
def test_strict_decay_follows_from_form(rhs):
    assert recognize(_model(z=rhs), "y")["memory_forcing"] == ["v", "w"]


@pytest.mark.parametrize(
    "rhs",
    [
        "-s*z+w+v",
        "-abs(s)*z+w+v",
        "-(s**2)*z+w+v",
        "-min(abs(s),0.2)*z+w+v",
        "-exp(s)*z+s*z+w+v",
        "-z/s+w+v",
        "exp(s)*z+w+v",
        "s*w+v",
        "-z+w*t+v",
        "-z+w+v+y",
        "-z+w*v",
        "-z+w**2+v",
        "-z+w+exp(v)",
        "-z+w/(1+v)",
        "-exp(s+w)*z+v",
    ],
)
def test_feedback_nonlinearity_and_unproven_memory_sign_abstain(rhs):
    assert recognize(_model(z=rhs), "y") is None


@pytest.mark.parametrize(
    "rhs",
    ["-r*y+z", "-y+z*t", "-y+v*z", "-y+z+down", "-y+max(z,0)", "-y+v"],
)
def test_both_equations_must_be_affine_and_closed(rhs):
    assert recognize(_model(y=rhs), "y") is None


def test_extra_differential_input_and_validation_failures():
    model = _model(y="-y+z+other")
    g, f = model["graph"], model["formula"]
    g["variable_types"]["other"] = "differential"
    g["initializers"]["other"] = {"mode": "value"}
    g["sources"]["other"] = ["v"]
    f["initializers"]["other"] = "0"
    f["equations"]["other"] = "v"
    assert recognize(model, "y") is None
    f["equations"]["other"] = "unsafe(v)"
    with pytest.raises(ValueError):
        recognize(model, "y")
    f["equations"]["other"] = "w"
    with pytest.raises(ValueError, match="needs"):
        recognize(model, "y")
