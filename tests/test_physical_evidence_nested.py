import numpy as np
import pytest

from scripts.physical_evidence import bayes, decision, nested
from scripts.physical_evidence.geometry import Policy, Space


def question():
    x = np.linspace(-1, 1, 24)
    v = Space.affine("state", x)
    a = Space.affine("observable", x**2)
    b = Space.affine("reconstruction", x + 0.05 * np.sin(12 * x))
    claims = nested.tracking(v, ((a,), (b,)))
    rule = Policy(0.1, 0.05 / 9, 0.95)
    prior = bayes.centered_prior(np.array([x, x**2]), 0.0, 1.0)
    return x, v, a, claims, rule, prior


def test_a_credible_reconstruction_withholds_specificity_and_keeps_tracking():
    x, _, _, claims, rule, prior = question()
    record = claims.assess(prior, x, 0.008, rule)
    assert record["endorsed_exclusions"] == ["constant", "observable"]
    assert record["causal_role"] == "not_assessed"
    assert record["levels"][2]["status"] == "unresolved"
    assert record["levels"][2]["nominal_upper"] < 0.01
    assert claims.assess(prior, x**2, 0.008, rule)["endorsed_levels"] == 0


def test_an_exact_alias_blocks_only_the_stronger_claim():
    x, z, a, _, rule, prior = question()
    alias = Space.affine("rate", -2 * x + 8)
    c = nested.tracking(z, ((alias,), (a,)))
    r = c.assess(prior, x, 0.01, rule)
    assert r["endorsed_levels"] == 1 and len(r["levels"]) == 2
    assert r["levels"][1]["reason"] == "unseparated_spaces:rate"
    with pytest.raises(ValueError):
        c.assess(prior, np.stack([x, x]), 0.01, rule)


def test_stopping_preserves_original_trial_indices_and_does_not_pool_draws():
    x, _, _, claims, rule, prior = question()
    rng = np.random.default_rng(1)
    draws = np.array([x**2, x, x * 5, x**2, x]) + rng.normal(0, 0.02, (5, 24))
    observed, first = claims.evaluate(prior, draws, 0.02, rule)
    assert observed.tolist() == [0, 2, 3, 0, 2]
    assert len(first) == 1
    alone = np.column_stack(
        [
            decision.evaluate(p, prior, draws, 0.02, rule).robust_endorse
            for p in claims.panels
        ]
    )
    assert np.array_equal(np.cumprod(alone, axis=1).sum(axis=1), observed)


def test_nested_groups_are_required():
    _, z, a, *_ = question()
    with pytest.raises(ValueError):
        nested.Claims(z, ())
    with pytest.raises(ValueError):
        nested.Claims(z, ((a,), ()))
    with pytest.raises(ValueError):
        nested.Claims(z, ((a,), (a,)))
    with pytest.raises(ValueError):
        nested.Claims(z, ((Space.affine("f", np.ones(34)),),))
