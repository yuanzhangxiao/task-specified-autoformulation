"""Counterexamples with the same reachability and distinct kernel behavior."""

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.mechanism_effects import predict, walks


def test_walks_include_odd_cycles_but_not_negative_diagonal_waiting():
    assert walks.fixed([[-2]], [-1], [1]) == {
        "last": "positive",
        "path": "nonzero",
        "walks": "negative",
        "simple": "negative",
    }
    p = predict.one([[0, -2], [2, 0]], [1, 0], [1, 0])
    assert p["graph"]["simple"] == "positive"
    assert p["graph"]["walks"] == "mixed"
    assert p["certificate"]["global"] == "changes"
    assert walks.signs(-1, 0) == walks.NEG and walks.signs(0, 1) == walks.POS
    with pytest.raises(ValueError):
        walks.signs(1, -1)
    with pytest.raises(ValueError):
        walks.propagate([[walks.NEG]], [walks.POS], [])


def test_control_resume_rejects_changed_equations_and_unexpected_labels(tmp_path):
    target = tmp_path / "output"
    src = tmp_path / "cases.json"
    case = {"id": "u", "D": [[-1, 0], [0, -1]], "b": [1, 1], "c": [-1, 1]}
    pin = ids.write(src, {"cases": [case]})[ids.DIGEST]
    first = predict.panel(src, pin, target)
    assert first == predict.panel(src, pin, target)
    row = first["choices"]["u"]
    assert row["graph"]["path"] == "nonzero"
    assert row["certificate"]["identity"] == "zero"
    with pytest.raises(ValueError):
        predict.panel(src, "0" * 64, target)
    for i, cases in enumerate([[case, case], [case | {"answer": 4}]]):
        other = tmp_path / f"bad{i}"
        alt = ids.write(other, {"cases": cases})[ids.DIGEST]
        with pytest.raises(ValueError):
            predict.panel(other, alt, tmp_path / f"invalid{i}")
