"""Executable examples for the operator and search limits of formal-open-loop-1."""

import math

import pytest

from scripts.coupled_revision import operators
from scripts.formal_evaluation import identity
from scripts.protected_rehearsal import run
from scripts.shape_arguments import operations, policies


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("tanh(T)*exp(-T**2)", lambda x: math.tanh(x) * math.exp(-(x**2))),
        ("log(2+T)", lambda x: math.log(2 + x) - math.log(2)),
    ],
)
def test_new_compositions_share_the_two_continuous_implementations(text, expected):
    """A proposal can be outside the starting menu and executable on the box."""
    operation = operations.normalize(text)
    assert operation not in policies.LIBRARY
    term = {"operation": operation, "template": "A*X", "settings": [1.0]}
    for x in (-1.0, -0.5, 0.0, 0.5, 1.0):
        for implementation in operators.numerical, operators.symbolic:
            assert float(implementation(term, x, 0)) == pytest.approx(expected(x))


@pytest.mark.parametrize(
    ("text", "value", "reason"),
    [
        ("log(T)", math.log(0.5), "Positive argument"),
        ("gamma(2+T)", math.gamma(2.5), "Not supported"),
    ],
)
def test_distinguish_domain_error_from_missing_implementation(text, value, reason):
    """Both look finite at the observed point. Only one has a domain error."""
    assert math.isfinite(value)
    with pytest.raises(ValueError, match=reason):
        operators.checked(operations.normalize(text), "A*X", (1.0,))


def test_registration_matches_the_actual_per_attempt_enforcement():
    limits = identity.rules()["primary"]
    slot = {
        "calls": limits["max_evaluations_per_revision_slot"],
        "audits": [None] * limits["max_audits_per_revision_slot"],
    }
    for kind, cap in limits["revision_slots"].items():
        log = [dict(slot, tag=f"{kind}{i}") for i in range(cap)]
        assert run.budget(log)[kind]["attempts"] == cap
        with pytest.raises(ValueError, match="Exceeded"):
            run.budget([*log, dict(slot, tag=f"{kind}{cap}")])
        # Even if the total count still fits, an individual overrun must fail.
        for change in ({"calls": slot["calls"] + 1}, {"audits": slot["audits"] + [0]}):
            with pytest.raises(ValueError, match="Exceeded"):
                run.budget([log[0] | change, log[1] | {"calls": 0, "audits": []}])
