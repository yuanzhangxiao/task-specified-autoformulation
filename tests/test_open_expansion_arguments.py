"""Coverage control for the exploratory operation-only interpretation."""

import pytest

from scripts.open_expansion import arguments


def test_reuse_unary_names_and_preserve_slot_count():
    values = ["B*Junk(Y)", "A*cos(X*Y)+atan(X)", "X**3"]
    a = arguments.roster(values)
    assert len(a) == 6
    assert [t for s, t, r in a[:3]] == values
    assert a[3:] == [
        ("20b", values[0], True),
        ("weighted", "cos(A*X+B*Y)", False),
        ("20b", values[2], True),
    ]
    assert arguments.direct("atan(A*X+B*Y)") == "atan"
    assert arguments.direct("atan(A*X+B*Y)+sin(Y)") is None
    assert arguments.direct("atan(A*tanh(X+Y)+B*Y)") is None
    with pytest.raises(ValueError):
        arguments.roster(["X"])


def test_random_expected_keeps_draws_matched():
    rows = []
    for j in range(2):
        for i in range(2):
            rows.append(
                {
                    "group": "operation",
                    "draw": str(j),
                    "target_operator": "cos" if i else "erf",
                    "proposed": ["cos"] if i == j else ["erf"],
                    "winner": {"terms": []},
                    "score": {"status": "ok", "nmse": 1.0, "relative_rate": 1.0},
                    "offers": [],
                    "subsets": 1,
                    "cpu": 0.0,
                    "base": 2.0,
                }
            )
    info = arguments.summarize(rows)["overall"]
    assert info["mean"] == 1
    assert info["offered"] == info["random_expected"] == 2
    assert info["directly_representable"] == 4
