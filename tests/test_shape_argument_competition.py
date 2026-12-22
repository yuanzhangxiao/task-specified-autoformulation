"""Compete before fitting, treating a redundant amplitude as the same operation."""

import pytest

from scripts.shape_arguments import competition as comp
from scripts.shape_arguments import competition_review


def test_absorb_only_the_exterior_gain():
    assert comp.core("C*tanh(T)") == comp.core("2*tanh(T)+1")
    assert comp.core("tanh(T+C)") != comp.core("tanh(T)")
    assert comp.core("C*tanh(C*T)") != comp.core("tanh(T)")
    assert comp.core("0*tanh(T)") != comp.core("tanh(T)")
    assert comp.core("C*T + T**3") != comp.core("T**3")
    with pytest.raises(ValueError):
        comp.core("T + __invalid__")


def test_measured_gain_preserves_slots_on_ties():
    bank = ["sin(T)", "cos(T)", "tanh(T)", "atan(T)", "sinh(T)", "exp(-T**2)"]

    def item(x):
        return {"proposal": x, "template": "A*X"}

    extra = ["C*tanh(T)", "log(1+T**2)", "T**2"]
    menu = {"library_shape": list(map(item, bank)), "lm_shape": list(map(item, extra))}
    table = {
        k: {"status": "ranked", "ranking": [{"score": v, "template": "A*X"}]}
        for k, v in zip(
            bank + extra,
            [0.99, 0.95, 0.89, 0.82, 0.8, 0.7, 0.89, 0.7, 0.6],
            strict=True,
        )
    }
    assert comp.choose(menu, table, "lm_shape") == menu["library_shape"]
    table[extra[1]]["ranking"][0]["score"] = 0.88
    result = comp.choose(menu, table, "lm_shape")
    assert result[3] == item(extra[1]) and item("C*tanh(T)") not in result
    assert len(result) == 6 and item(bank[-1]) not in result
    menu["lm_shape"][1]["template"] = "A*Y"
    with pytest.raises(ValueError, match="nomination"):
        comp.choose(menu, table, "lm_shape")


def test_equation_weights_and_failed_forecasts_preserved():
    original = {
        "a": {
            "group": "test",
            "op": "sin(T)",
            "rank": 1,
            "block": 0,
            "means": {"library_shape": 0.1, "library_combined": 0.2},
        }
    }
    observed = {
        "a": {
            "0": {
                m: {
                    "score": {"nmse": i, "rk4": i, "status": "ok"},
                    "promoted": 1,
                    "retained": 0,
                }
                for i, m in enumerate(comp.ARMS)
            }
        }
    }

    def stats():
        return competition_review.summarise(original, observed)["summary"]["all"]

    assert stats()["shuffle"] == 2 and stats()["compete"] == 0
    observed["a"]["0"]["lm_shape"]["score"] = {"nmse": None, "status": "pole"}
    assert stats()["compete"] is None and stats()["compete_failed"] == 1
    with pytest.raises(ValueError):
        competition_review.summarise(original, {})
