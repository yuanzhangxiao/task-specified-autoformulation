import pytest

from scripts.probability_challenge import limits, transfer


def test_only_known_alternative_is_used():
    assert limits.maximum(0) == pytest.approx(0.025)
    assert limits.maximum(1.96**2) == pytest.approx(0.5, abs=0.0001)
    with pytest.raises(ValueError):
        limits.maximum(-1)
    params = dict(limits._parameters(826, 1))
    rows = [
        limits.energies(d, params[d.truth["block"]]) for d in transfer.draws(826, 1)
    ]
    assert all(r["az"] + r["bz"] == 0 for r in rows if r["class"] in "NC")
    for regime in ("tied", "unexcited"):
        q = limits._group([r for r in rows if r["regime"] == regime])
        assert q["effect"]["ab"]["mean_optimal_power"] == pytest.approx(0.025)
    q = limits._group([r for r in rows if r["regime"] == "step"])
    assert q["history"]["b"]["exact_zero"] == 4
    assert q["history"]["ab"]["mean_optimal_power"] > 0.6
