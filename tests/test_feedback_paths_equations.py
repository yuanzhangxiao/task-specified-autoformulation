"""The displayed shared flux must stay one equation with opposite signs."""

from dataclasses import asdict

import numpy as np

from scripts.feedback_paths.equations import parent, polynomial, render
from scripts.feedback_paths.graph import Flow, Model
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_integrate import fixture


def test_signed_flux_and_initials():
    f, d, p = fixture("log")
    r = {"option": {"model": asdict(f.model)}, "result": {"theta": p.tolist()}}
    v = render(brief(), r, d.info)
    body = "\n".join(v["equations"])
    assert body.count("v2") == 3 and body.count("v1") == 3
    assert "v2 = 0.19 · asinh(z2/0.47) · y1" in body
    assert "dz2/ds = v1 - v2" in body
    assert v["starts"][1:] == ["z1(0) = 1.2", "z2(0) = 0"]
    assert "u1 = drive" in v["axes"][2]


def test_public_time_and_balanced_monomials_reproduce_scaled_field():
    """Compare both equations, including a repeated shared interaction."""
    rng = np.random.default_rng(1283)
    for factors in (("y1", "z1"), ("u1", "y1", "z1")):
        model = Model(
            ("stock",),
            (
                Flow(("+y1", "+z1"), "level", factors),
                Flow(("-z1",), "level", tuple(reversed(factors))),
                Flow(("-y1",), "level", ("y1",)),
                Flow(("+z1",), "level", ("u1",)),
            ),
        )
        fitted = np.array([0.4, 2.4, 1.2, 3.1])
        units, rates = polynomial(model, fitted, {"y1": 2.0, "u1": 8.0}, 4.0)
        key = tuple(sorted(factors))
        if len(key) == 2:
            assert np.isclose(rates["y1"][key], 1.0)
        else:
            assert np.isclose(rates["y1"][key], -rates["z1"][key])
        for _ in range(3):
            y, z, u = rng.uniform(0.1, 3, 3)
            levels = {"y1": y, "z1": z, "u1": u}
            v = np.prod([levels[a] for a in factors])
            dy, dz = 0.4 * v - 1.2 * y, 3.1 * u - 2 * v
            for s, rate in (("y1", dy), ("z1", dz)):
                got = sum(
                    c * np.prod([units[a] * levels[a] for a in keys])
                    for keys, c in rates[s].items()
                )
                assert np.isclose(got, rate * units[s] / 4.0)
    field, d, p = fixture("hill")
    assert polynomial(field.model, p, {}, d.info["duration"]) is None


def test_exhibit_escapes_untrusted_labels_without_altering_the_text():
    import json

    import pytest

    from scripts.feedback_paths.exhibit import encode

    raw = {"role": '</script><script>alert("test")</script>&\u2028'}
    rendered = encode(raw)
    assert not any(v in rendered for v in "<>&\u2028")
    assert json.loads(rendered) == raw
    with pytest.raises(ValueError):
        encode({"coefficient": float("nan")})


def test_parent_equations_use_the_same_names_across_optimizer_routes():
    record = {
        "equations": {
            "variables": {
                "@lag": {"expression": "k*(signal-z)"},
                "obs": {"expression": "z-exp(r)*obs"},
            },
            "symbols": {"z": "@lag"},
        },
        "parameters": {"k": 1, "r": -0.8, "c": 0.3},
        "initials": {"@lag": {"expression": "c"}},
    }
    envelope = {
        "kind": "equation",
        "record": record,
        "names": {"obs": "position", "signal": "drive"},
    }
    for method in ("original", "saved_fit", "refined_checkpoint"):
        record["method"] = method
        result = parent(brief(), envelope)
        assert result["equations"] == [
            "dz1/dt = (1)*(u1-z1)",
            "dy1/dt = z1-exp((-0.8))*y1",
        ]
        assert result["starts"][-1] == "z1(0) = (0.3)"
    assert parent(brief(), envelope | {"kind": "numerical_only"}) is None
