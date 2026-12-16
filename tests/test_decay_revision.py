"""Controls for splitting a driver off a shared response memory."""

from copy import deepcopy
from math import log

import numpy as np
import pytest

from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.decay_revision import propose


def _case():
    contract = {
        "mode": "system",
        "targets": ["flow", "stock"],
        "external_inputs": ["rain", "pulse"],
        "auxiliaries": [],
        "requirements": [],
        "required_paths": [],
        "initialization_mode": "shared_causal_initialization",
    }
    spec = {
        "graph": {
            "variable_types": {
                "flow": "differential",
                "pool": "differential",
                "draw": "algebraic",
                "stock": "differential",
            },
            "initializers": {
                "flow": {"mode": "observed_initial", "channel": "flow"},
                "stock": {"mode": "observed_initial", "channel": "stock"},
                "pool": {"mode": "value", "scope": "shared_training"},
            },
            "sources": {
                "flow": ["pool", "flow", "pulse"],
                "pool": ["pool", "rain", "pulse"],
                "draw": ["flow"],
                "stock": ["stock", "draw", "pulse"],
            },
        },
        "formula": {
            "equations": {
                "flow": "-exp(r)*flow + 3*pool + (pulse-0)*direct",
                "pool": "rain - (exp(q)*pool + slow*((pulse-0)/4))",
                "draw": "abs(r)*flow",
                "stock": "exp(r)*(draw + extra*pulse-stock)",
            },
            "initializers": {"pool": "initial"},
            "parameters": {
                "q": -2,
                "r": -1,
                "direct": 0.2,
                "slow": 0.7,
                "extra": 0.03,
                "initial": 2,
            },
        },
    }
    kwargs = {
        "target": "flow",
        "memory": "pool",
        "driver": "pulse",
        "parameters": spec["formula"]["parameters"] | {"q": log(0.3)},
        "rate": 0.3,
    }
    return contract, spec, kwargs


def _curves(spec, p):
    graph, f = spec["graph"], spec["formula"]
    model = solver._Rollout(graph, f, ["flow", "stock"], 4)
    data = [
        {
            "trajectory_id": f"train_{i}",
            "time": [0, 1, 2, 3, 4, 5],
            "inputs": {"rain": [0, 2, 0, 1, 0, 0], "pulse": [0, 0, i, i, 0, 0]},
            "targets": {"flow": [1] * 6, "stock": [4] * 6},
            "auxiliaries": {},
            "covariates": {},
        }
        for i in (0, 1)
    ]
    records = [model.record(r) for r in solver._rows(data, "train")]
    return np.stack(
        [y for y, _ in model.run(records, [p[n] for n in model.parameters])]
    )


def test_split_embeds_parent_preserves_untreated_and_is_jointly_affine():
    c, spec, kw = _case()
    before = deepcopy((c, spec, kw))
    parent = _curves(spec, kw["parameters"])
    item = propose(c, spec, **kw)
    assert item == propose(c, spec, **kw)
    assert (c, spec, kw) == before
    assert item["gains"] == ["direct", "extra", "slow"]
    assert item["target_gains"] == ["direct", "slow"]
    assert item["memory_gain"] == "slow"
    child, p = item["spec"], item["parameters"]
    assert child["formula"]["parameters"] == p
    assert child["formula"]["initializers"][item["state"]] == "0"
    np.testing.assert_allclose(_curves(child, p), parent, atol=1e-12, rtol=0)
    p[item["rate_parameter"]] = log(1.9)
    base = _curves(child, p)
    delta = {"direct": 1.9, "extra": -0.4, "slow": -1.1}
    combined = _curves(child, p | {k: p[k] + v for k, v in delta.items()})
    assert not np.allclose(base[1], parent[1])
    np.testing.assert_array_equal(combined[0], parent[0])
    expected = base + sum(
        _curves(child, p | {k: p[k] + v}) - base for k, v in delta.items()
    )
    np.testing.assert_allclose(combined, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    ("equation", "expression"),
    [
        ("pool", "-exp(q)*pool + slow*(pulse-2) + rain"),
        ("pool", "-exp(q)*pool + slow*pulse + rain + pulse"),
        ("pool", "-exp(q)*pool + slow*pulse + slow*rain"),
        ("stock", "extra*pulse*stock + draw"),
        ("stock", "extra*pulse + abs(draw)-stock"),
        ("stock", "extra*pulse + draw - stock**2"),
        ("pool", "-q*pool + slow*pulse + rain"),
    ],
)
def test_no_revision_for_uncertain_locality_or_affinity(equation, expression):
    c, s, kw = _case()
    s["formula"]["equations"][equation] = expression
    assert propose(c, s, **kw) is None


def test_other_memory_client_and_non_driver_changes_abstain():
    c, s, kw = _case()
    for override in ({"driver": "stock"}, {"memory": "flow"}, {"target": "stock"}):
        assert propose(c, s, **(kw | override)) is None
    assert propose(c | {"balance": True}, s, **kw) is None
    s["formula"]["equations"]["stock"] += "+pool"
    s["graph"]["sources"]["stock"].append("pool")
    assert propose(c, s, **kw) is None


def test_names_avoid_collisions_and_initializer_gains_are_frozen():
    c, s, kw = _case()
    c["external_inputs"].append("splitMemory0")
    s["formula"]["initializers"]["pool"] = "initial+extra"
    m = propose(c, s, **kw)
    assert m["state"] != "splitMemory0"
    assert m["gains"] == ["direct", "slow"]
    s["formula"]["initializers"]["pool"] = "initial+slow"
    assert propose(c, s, **kw) is None


def test_negative_multiplier_keeps_sign_and_parent_comment_cannot_drop_edit():
    c, s, kw = _case()
    s["formula"]["equations"]["pool"] = "-slow*pulse-exp(q)*pool+rain"
    s["formula"]["equations"]["flow"] += " # original response"
    s["evidence"] = {"score": 0, "review": "old"}
    m = propose(c, s, **kw)
    child = m["spec"]
    assert m["state"] in child["formula"]["equations"]["flow"]
    assert child["evidence"] == {"assignments": [], "offsets": {}}
    np.testing.assert_allclose(
        _curves(child, m["parameters"]), _curves(s, kw["parameters"]), atol=1e-12
    )
    s["evidence"]["offsets"] = {"stock": "unknown"}
    with pytest.raises(ValueError, match="offsets"):
        propose(c, s, **kw)


def test_malformed_parent_and_bad_rate_rejected():
    c, s, kw = _case()
    with pytest.raises(ValueError, match="positive"):
        propose(c, s, **(kw | {"rate": float("nan")}))
    with pytest.raises(ValueError, match="vector"):
        propose(c, s, **(kw | {"parameters": {}}))
    s["formula"]["equations"]["pool"] = "forbidden(pulse)"
    with pytest.raises(ValueError):
        propose(c, s, **kw)
