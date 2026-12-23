"""The same truth can be retained, undisclosed and scientifically ambiguous."""

import numpy as np
import pytest

from scripts.ordered_assessment import metrics, storage


def test_probabilities_and_coverage_have_different_denominators():
    rows = [
        {
            "label": k,
            "decisions": {"x": i},
            "fit": [1 / 3] * 3,
            "raw": p,
            "withhold": ["warning"] if j == 0 else [],
            "warning": j == 0,
        }
        for j, (k, i, p) in enumerate(
            [
                ("H", 2, [0, 0, 1]),
                ("C", 2, [0, 0, 1]),
                ("H", 1, [0.5, 0.5, 0]),
                ("N", 0, [1, 0, 0]),
            ]
        )
    ]
    r = metrics.summary(rows, "x", [], cfg=storage.settings())
    a = r["primary"]
    assert a["false"]["k"] == 1 and a["ban_power"]["k"] == 3
    assert a["effect_included"]["k"] == 2
    assert a["utility"] == 1 and a["memory_power"]["n"] == 2
    assert a["wordings"]["over_restrictive"]["challenge_if_current"]["k"] == 1
    p = r["diagnostics"]["disclosed"]
    assert p["n"] == 3 and p["confident_wrong"]["k"] == 1
    assert p["brier"] == pytest.approx(3.5 / 3)
    assert sum(w[0] for w in p["curves"]["N"]["bins"]) == 3
    assert r["diagnostics"]["either"]["k"] == 2


def test_same_record_appearing_twice_cannot_cut_uncertainty():
    y = np.full(4, 2)
    d = np.array([1, 2, 0, 0])
    v = np.zeros_like(y)
    a = metrics.paired(y, d, v, np.arange(4))
    assert a["se"] == pytest.approx(np.std(d, ddof=1) / 2)
    b = metrics.paired(
        np.tile(y, 3), np.tile(d, 3), np.tile(v, 3), np.tile(np.arange(4), 3)
    )
    assert a["se"] == pytest.approx(b["se"])
    c = metrics.paired(y, d, v, [1, 1, 2, 3])
    assert c["reward_difference"] == a["reward_difference"]
    with pytest.raises(ValueError):
        metrics.paired(y, d, v, [1, 1, 2, 3], [1, 2, 2, 3])


def test_omitted_denominators_and_probabilities():
    assert metrics.rate([])["rate"] is None
    assert metrics.probs([], [], None) is None
    assert metrics.interval(0, 48)[0] == 0
    assert metrics.interval(0, 48)[1] == pytest.approx(1 - 0.025 ** (1 / 48))
    with pytest.raises(ValueError):
        metrics.interval(0, 0)
    with pytest.raises(ValueError):
        metrics.probs(np.array([1]), np.ones((1, 3)), None)
