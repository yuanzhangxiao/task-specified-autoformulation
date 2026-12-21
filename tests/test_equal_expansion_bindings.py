"""Map iteration must not silently choose the first slot in a bounded search."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from scripts.equal_expansion import binding_check, menus, panel, select
from scripts.equal_expansion import binding_order as order
from tests.test_equal_expansion_breadth import configure
from tests.test_equal_expansion_menus import CLUE, SUGGESTED, schema


def test_counterfactual_never_selects_the_best_order():
    x = {
        "declared": 1.0,
        "reversed": 0.25,
        "training_declared": 1.0,
        "training_reversed": 0.1,
    }
    y = {
        "declared": 0.5,
        "reversed": 0.5,
        "training_declared": 0.1,
        "training_reversed": 0.1,
    }
    rows = {str(i): dict.fromkeys(menus.METHODS, item) for i, item in enumerate([x, y])}
    for arm, stats in binding_check.summarize({"sample": rows}).items():
        assert arm in menus.METHODS
        assert stats["declared"] == 0.75
        assert stats["reversed"] == 0.375
        assert stats["changed_training"] == stats["changed_forecasts"] == 1


def test_role_order_overrides_alphabetic_order():
    keys = ("wind", "air", "feed")
    original = schema(*keys)
    backwards = dict(sorted(original.items()))
    canonical = order.ordered_slots({"external_inputs": list(keys)}, backwards)
    assert list(canonical) == list(original)
    assert menus.portfolio(original, CLUE, SUGGESTED) == menus.portfolio(
        canonical, CLUE, SUGGESTED
    )
    for invalid in [
        ("wind", "air"),
        ("wind", "air", "wind"),
        ("wind", "air", "other"),
        set(keys),
    ]:
        with pytest.raises(ValueError, match="distinct declared"):
            order.ordered_slots({"external_inputs": invalid}, backwards)


def test_restored_choices_are_identical_for_every_arm(tmp_path, monkeypatch):
    configure(tmp_path, monkeypatch)
    monkeypatch.setattr(order, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(panel, "simulate", lambda *_: pytest.fail("opened simulator"))
    select.select(tmp_path, False)
    select.select(tmp_path, True)
    with pytest.raises(FileNotFoundError):
        order.load(tmp_path)
    trained = order.train(tmp_path)
    assert trained == order.train(tmp_path)
    checked, records = order.load(tmp_path)
    assert trained == checked and len(records["case-000"]) == 3
