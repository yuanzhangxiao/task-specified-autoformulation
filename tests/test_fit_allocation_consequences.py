"""An integrator is a state property, not a claim about an observed trajectory."""

import pytest

from scripts.fit_allocation import consequences as c
from scripts.transfer_hybrid import fit
from scripts.transfer_hybrid.modes import Term


def test_same_memory_can_realize_incompatible_observations():
    z = Term("x1", "integral")
    cubic = z.unit(op="X^3", after=True)
    through = z.unit(op="X^3")
    bounded = z.unit(op="tanh(A*X)", after=True)
    for t, degree in [(cubic, 3), (through, 1), (bounded, 0)]:
        output = c.sustained(t, -2)
        assert output["power"] == degree
        assert output["bounded"] == (degree == 0)
    step = c.pulse([cubic], [-2], 17)
    assert step["doubling"] == "more" and step["ratio"] == 8
    assert c.stress(c.sustained(cubic, -2), step) == {
        "temporary": False,
        "bounded": False,
        "linear_ramp": False,
    }
    assert c.sustained(bounded, -2)["limit"] == -2
    assert c.sustained(bounded.unit(op="abs(X)"), -2)["bounded"] is None
    assert c.sustained(bounded.unit(op="sin(A*X)"), -2)["limit"] is None
    assert c.sustained(bounded.unit(op="X/(1+A*abs(X))", scale=2.0), -2)["limit"] == -1


@pytest.mark.parametrize("mode", ["velocity", "adapt", "lag", "cascade", "ring"])
def test_zero_and_nonzero_limits(mode):
    t = Term("x1", mode, "X^2", True)
    s = c.stress(c.sustained(t, 2.0), c.pulse([t], [2.0], 32))
    assert s["temporary"] == (mode in ("adapt", "velocity"))
    assert s["bounded"] and not s["linear_ramp"]


def test_shared_route_does_not_imply_agreement():
    a, b = Term("x1", "lag"), Term("x1", "lag", rate=0.48)
    state = {"driver": "x1", "mode": "lag", "sign": "positive", "doubling": "twice"}
    states = [
        state,
        state | {"mode": "integral"},
        state | {"sign": "open", "doubling": "open"},
    ]

    def under(g):
        pick = fit.Hypothesis((a, b), (0, 1, g), (0, 1), 0.3, 0.9, 2).record()
        return c.audit({"pick": pick, "refit": [0.0, -1.0, g]}, states, 65)

    assert [v["status"] for v in under(3)["claims"]] == [
        "mixed",
        "absent",
        "unresolved",
    ]
    assert under(-1)["claims"][0]["status"] == "contradicted"
    assert c.verdict(state, c.pulse([a, a], [-1, 1], 32)) == "unresolved"
    with pytest.raises(ValueError, match="Empty"):
        c.pulse([], [], 13)
