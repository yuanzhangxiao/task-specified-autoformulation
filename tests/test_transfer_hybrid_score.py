from copy import deepcopy

import numpy as np
import pytest

from scripts.transfer_hybrid import (
    compare,
    draws,
    issue,
    operators,
    science,
    score,
    train,
)


def test_equal_system_weights_and_practical_ties():
    def row(group, system, output, y):
        def one(p):
            return {m: {"mean": y + int(p.endswith("829"))} for m in compare.METHODS}

        return {
            "group": group,
            "system": system,
            "output": output,
            "answers": {p: one(p) for p in train.POLICIES},
        }

    rows = [row("physical", "multi", i, float(i)) for i in range(3)] + [
        row("physical", "single", 0, 9.0),
        row("included", "a", 0, 0.01),
        row("included", "b", 0, 0.03),
        row("transfer", "c", 0, 0.2),
    ]
    tab = compare.system_means(rows)
    panel = compare.panels(tab)
    assert panel["physical"]["score"]["mean"] == {"D": 5.0, "L": 5.5, "LF": 5.5}
    assert panel["physical"]["score"]["n"] == 2
    assert panel["simulated"]["score"]["n"] == 3
    assert "interval" not in panel["physical"]["score"]["LF-D"]
    assert panel["simulated"]["score"]["LF-D"]["interval"] == [0.5, 0.5]
    assert compare.panels(compare.system_means(reversed(rows))) == panel
    assert compare.direction(1.0499, 1.0) == compare.direction(0, 0.000099) == "tie"
    assert (
        compare.direction(0.001, 0.01) == "lower"
        and compare.direction(2.0, 1.0) == "higher"
    )
    with pytest.raises(ValueError):
        compare.system_means(rows + rows[:1])
    with pytest.raises(ValueError):
        compare.system_means(rows[1:])


def test_predicted_and_actual_distinctions():
    left = np.array([[2.0, 3.0, 8.0], [-2.0, 2.0, -1.0]])
    target = np.array([[4.0, 3.0, 1.0], [1.0, 1.0, 1.0]])
    right = np.ones_like(target)
    before = issue.normgap(left, right, 1.0)
    after = score.distinguish(before, target)
    assert "observed" not in before and after["observed"] == 1
    assert after["tick"] == 2 and after["event"] == 0 and after["closer"] == "right"
    assert score.loss(target, right, 2.0)["mean"] == pytest.approx(13 / 12)
    with pytest.raises(ValueError):
        score.loss(target, left[:1], 2.0)


def test_existing_and_missing_laws_assessed_in_separate_code():
    for i, case in enumerate(draws.synthetic(37)):
        if i >= 32:
            break
        d = case.audit
        fact = science.predicted_facts(d, 1.0, 65)
        assert fact["sign"] in ("positive", "negative")
        present = any(
            operators.matches(science.shape(d, 1.0), v) for v in operators.NATIVE
        )
        assert present == (i < 16)
        other = deepcopy(d)
        other["coefficient"] *= -1
        changed = science.predicted_facts(other, 1.0, 65)
        assert (
            fact["sign"] != changed["sign"] and fact["doubling"] == changed["doubling"]
        )
        tag = {"driver": "x" + str(d["driver"] + 1), "mode": science.MODES[d["mode"]]}
        row = science.prediction(d, [tag | fact], [1.0, 1.0, 1.0], 65)
        assert row["nominated_role"] and row["specified_both"] and row["correct_both"]
        if d["law"] == "square":
            assert fact["ratio"] == pytest.approx(4.0)
        if d["law"] == "linear":
            assert fact["ratio"] == pytest.approx(2.0)
