"""A second, pairwise calculation of the registered weighted floor."""

from types import SimpleNamespace

import pytest

from scripts.protected_functions import bounds


def _row(b, y, *, fixed=0, signal=0):
    n = len(y)
    return {
        "trajectory_id": "one",
        "time": list(range(n)),
        "inputs": {"x": [signal] * n},
        "auxiliaries": {"other": [b] * n},
        "targets": {"resp": y},
        "covariates": {"setting": fixed},
    }


ALIASES = {"u1": "x", "u2": "other", "y1": "resp"}
SCOPE = {"y1": {"supplied": ["u1"]}}


def test_partial_prefix_weight_and_overlapping_pairs():
    rows = [
        _row(1, [0, 1]),
        _row(2, [0, 2, 5]),
        _row(3, [0, 3, 5, 10]),
        _row(4, [0, 70], fixed=3),
    ]
    weights = [1 / 4, 1 / 8, 1 / 12]
    mid = sum(i * w for i, w in enumerate(weights, 1)) / sum(weights)
    expected = sum(w * (i - mid) ** 2 / 4 for i, w in enumerate(weights, 1))
    v = {"resp": 4}
    actual = bounds.lower_bound(rows, ALIASES, v, SCOPE)
    assert actual == pytest.approx(expected)
    assert bounds.lower_bound(rows, ALIASES, v, {"y1": {"supplied": ["u1", "u2"]}}) == 0
    assert (
        bounds.lower_bound([rows[0], _row(2, [0, 5], signal=1)], ALIASES, v, SCOPE) == 0
    )
    assert bounds.lower_bound([rows[0], _row(2, [1, 5])], ALIASES, v, SCOPE) == 0
    with pytest.raises(ValueError, match="roster"):
        bounds.lower_bound(rows, ALIASES, v, {})


def test_pair_replay_preserves_only_starts_and_fixed_signals(monkeypatch):
    rows = [_row(1, [0, 1, 2]), _row(3, [0, 4, 5])]
    point = {
        "time": 2,
        "sample": 2,
        "gap_sd": 3,
        "low": 2,
        "high": 5,
        "low_index": 0,
        "high_index": 1,
    }
    witness = {"target": "y1", "source": "u2", "largest": point}
    t = SimpleNamespace(brief=SimpleNamespace(keys=ALIASES), rows=rows)

    def answer(t, model, q):
        assert "targets" not in q and q["initial"] == {"resp": 0}
        return {"curve": {"fallback": False, "targets": {"resp": [0, 0, 0]}}}

    monkeypatch.setattr(bounds.deploy, "answer", answer)
    trace = bounds.matched_pair(t, witness, {"old": {}})
    assert trace["actual"] == [[0, 1, 2], [0, 4, 5]]
    assert trace["predicted"]["old"]["series"] == [[0, 0, 0]] * 2
    control = {
        "bound": {"status": "checked", "bound": 2.25, "by_target": SCOPE},
        "retained_loss": 3,
    }
    assert bounds.check(t, control, rows, {"resp": 1}, 4) == {
        "training": 2.25,
        "released": 2.25,
    }
    with pytest.raises(ValueError, match="below"):
        bounds.check(t, control, rows, {"resp": 1}, 0)
    rows[1]["inputs"]["x"][1] = 1
    with pytest.raises(ValueError, match="single"):
        bounds.matched_pair(t, witness, {})
