"""Parameter-free predictions are conditional on the isolated equation."""

import math
from fractions import Fraction

import pytest
from scipy.integrate import quad

from scripts.hypothesis_expansion import certificate, shutoff


def profile(b, r):
    return shutoff.describe({"drive": "v", "loss": b, "readout": r})


@pytest.mark.parametrize("r,q", [(1, 1), (1, 3), (2, 2), (3, 2), (4, 1), (4, 3)])
@pytest.mark.parametrize("level,rate", [(2.5, 0.4), (0.7, 3.2)])
def test_ratio_checked_by_independent_separation_of_variables(r, q, level, rate):
    d = profile(f"{rate}*v**{r}", f"2*v**{q}")
    assert d["exact"]

    def time(fraction):
        limit = level * fraction ** (1 / q)
        return quad(lambda z: 1 / (rate * z**r), limit, level)[0]

    assert time(0.25) / time(0.5) == pytest.approx(d["ratio"])
    assert d["power"] == str(Fraction(r - 1, q))


def test_rational_laws_can_share_a_tail_but_have_different_shapes():
    a = profile("v**2", "v**2")
    b = profile("v**2", "v**2/(1+v)")
    assert a["exponent"] == b["exponent"] == "2"
    assert math.isclose(a["ratio"], 1 + math.sqrt(2))
    assert "ratio" not in b and not b["exact"]
    assert not b["plateau"]
    assert profile("v+v**2", "v/(1+v)")["ratio"] == 2
    assert profile("v+v**2", "v/(1+v)")["plateau"]
    assert not profile("v", "v+v**2")["exact"]


def test_shutoff_excludes_instantaneous_jump_and_distinguishes_dormant_rate():
    base = certificate.original()
    a = shutoff.describe(base["single"] | {"readout": "v**3", "direct": "v"})
    assert a["direct"] and a["ratio"] == 2
    assert shutoff.describe(base["serial"])["recovery"] == "delayed_peak"
    assert shutoff.describe(base["serial"] | {"speed": "v"})["recovery"] == "stationary"
    with pytest.raises(ValueError):
        profile("v", "1/v")


def test_matching_never_counts_an_unknown_quarter_time_as_a_conflict():
    slot = {"offers": {"control": {"id": "a"}, "primary": {"id": "b"}}}
    loss = {
        "offers": [
            {"slot": 0, "checks": {"control": {"id": "c"}, "plain": {"id": "b"}}}
        ]
    }
    t = {
        "a": profile("v**2", "v**2"),
        "b": profile("v**3", "v**2"),
        "c": profile("v**2", "v**2/(1+v)"),
    }
    rows = shutoff.contrasts([slot], t, loss, None)
    assert [row["different_ratio"] for row in rows] == [True, False]
    assert not any(row["plateau"] for row in rows)
