"""The control covers every unary operation the runtime implements."""

import pytest

from scripts.open_expansion import access, formula, history


def test_registry_order_and_budget():
    names = access.registry()
    assert names == [f"{f}(A*X+B*Y)" for f in sorted(formula.UNARY)]
    assert all(formula.compile_form(s).parameters == ("A", "B") for s in names)
    base = {"cpu": 0.5, "winner": {"loss": 1.0}}
    options = [
        {"cpu": 0.7, "winner": {"loss": 0.5}},
        {"cpu": 0.4, "winner": {"loss": 0.2}},
    ]
    assert access.choice(base, options, 0.8)["index"] == 0
    assert access.choice(base, options, 1.4)["index"] == 1
    assert access.choice(base, options, 2.0)["index"] == 2
    with pytest.raises(ValueError, match="budget"):
        access.choice(base, options, 0.3)


def test_older_answers():
    assert history.check_slot("sin(Y)", "old syntax failure")["newly_readable"] == 1
    assert history.check_slot("asinh(X+Y)", "unknown")["uses_extended_ops"] == 1
    assert history.check_slot("missing(X)", "unknown")["now_readable"] == 0
