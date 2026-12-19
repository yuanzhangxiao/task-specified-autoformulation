"""Check design-only reporting and guard against evidence reassignment."""

import json

import numpy as np
import pytest

from scripts.graph_release import adjudicate as a
from scripts.graph_release import disclosure as d
from scripts.graph_release import projection_study as ps
from tests.test_graph_release_adjudicate import cohort


def example():
    return [
        {
            "inputs": {
                "a": [1, 2, 0, 0],
                "b": [0, 2, 3, 1],
                "c": [4, 6, -2, 2],
                "k": [7] * 4,
            },
            "auxiliaries": {"u": [1, 2, 0, 0]},
            "covariates": {},
        }
    ]


def test_multi_source_redundancy_uses_same_role_and_exact_binary_values():
    x = example()
    # c = 4 + 3*a - 2*b. Each pair by itself is linearly independent.
    x[0]["inputs"]["c"] = [7.0, 6.0, -2.0, 2.0]
    r = d.relations(x)
    assert set(r) == {"a", "b", "c", "k"}
    assert r["k"]["constant"] and not r["a"]["constant"]
    coeff = r["c"]["coefficients"]
    assert set(coeff) == {"a", "b", "c"}
    x[0]["inputs"]["c"][0] = np.nextafter(7.0, 10.0)
    assert d.relations(x).keys() == {"k"}
    with pytest.raises(ValueError, match="Outcome"):
        d.relations([x[0] | {"targets": {}}])
    x[0]["inputs"]["a"][1] = np.inf
    with pytest.raises(ValueError, match="Nonfinite"):
        d.relations(x)


def test_constant_unseen_not_reported_as_ban_with_high_confidence():
    statement = {
        "nominal_both_sides": True,
        "posterior_named": 0.999,
        "alias_and_outside": {"lower": 0.995, "upper": 1},
    }
    claim = d.bayes.Claim(forbidden=frozenset({d.Fact("k", "y")}))
    for relation, other, reason in [
        (d.relations(example()), statement, "insufficient_independent_variation"),
        ({}, statement | {"nominal_both_sides": False}, "missing_model_comparison"),
    ]:
        r = d.report_one(claim, relation, other, "gaussian")
        assert r["status"] == reason
        assert (r["report_lower"], r["report_upper"], r["report_probability"]) == (
            0,
            1,
            None,
        )
        assert r["robust_point"] == 0.5 and r["worst_regret"] == 0.25
    assert d.report_one(claim, {}, statement, "gaussian")["report_probability"] == 0.999
    assert d.report_one(claim, {}, None, "paired")["robust_point"] is None


def test_consistency_with_frozen_challenges_and_named_prior():
    c, x, b, m = cohort()
    for rule in ["paired", "gaussian"]:
        e = a.evaluate(c, x + b, b, m, rule)
        design = [d.inputs(k) for k in x + b]
        report = d.assess(c, design, m, e)
        r = report["statements"]["y/forbidden_u"]
        assert report["review"] == "review_prohibition"
        if rule == "gaussian":
            assert r["roster_design_risk"]["prior"] == pytest.approx(
                e["bayesian"]["statements"]["y/forbidden_u"]["prior_named"]
            )
            assert r["report_probability"] is not None
        else:
            assert r["report_probability"] is None
        with pytest.raises(ValueError, match="Unbound"):
            d.assess(c, design, {}, e)


def test_no_replacement_of_model_or_reuse_of_data(tmp_path):
    x, b = ps.generate(ps.CASES["strong"], 0)
    (tmp_path / "proposer_prompt.txt").write_text(ps.PROMPT)
    f = tmp_path / "train.json"
    f.write_text(json.dumps({"name": "train", "rows": x + b}))
    raw = tmp_path / "model"
    d.frozen.fit_packet(raw, tmp_path)
    path = tmp_path / "review"
    s = d.run(path, raw, tmp_path)
    assert s["statements"] and d.run(path, raw, tmp_path) == s
    f.write_text(json.dumps({"name": "train", "rows": x + b[:-1]}))
    with pytest.raises(ValueError, match="Changed"):
        d.run(path, raw, tmp_path)
