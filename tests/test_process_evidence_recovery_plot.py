"""Illustrate failed absolute recovery, even when the contrast goes back to zero."""

import pytest

from scripts.process_evidence import figure
from scripts.process_evidence import recovery_plot as plot


def data():
    truth = {
        "absolute": {"height": -3, "tail": 0},
        "controlled": {"height": -3, "tail": 0},
    }
    old = {
        "absolute": {"height": -4, "tail": -4},
        "controlled": {"height": -2, "tail": 0},
    }

    def grade(revised):
        return {
            "source": "u",
            "target": "y",
            "kind": "adaptation",
            "pairs": [
                {
                    "on": 0,
                    "off": 1,
                    "step": 2.0,
                    "start": 0,
                    "plateau": 1,
                    "end": 3,
                    "observed": truth,
                    "predicted": truth if revised else old,
                    "supported": True,
                    "predicted_issues": [] if revised else ["absolute_no_return"],
                    "status": "consistent" if revised else "conflict",
                }
            ],
        }

    def series(name, x, y):
        return {
            "clock": [0, 1, 2, 3],
            "name": name,
            "measurements": {"response": x},
            "models": {"fixed": {"response": x}, "old": {"response": y}},
        }

    return {
        "aliases": {"u": "stimulus", "y": "response"},
        "table": {figure.PRIMARY: {"key": "fixed"}, figure.CONTROL: {"key": "old"}},
        "trials": {
            "fixed": {"grades": [grade(True)]},
            "old": {"grades": [grade(False)]},
        },
        "training": [
            series("up", [10, 7, 8, 10], [10, 7, 6, 6]),
            series("same", [10] * 4, [10, 9, 7, 6]),
        ],
    }


def test_every_qualifying_comparison():
    d = data()
    rows = list(plot.examples(d))
    assert len(rows) == 1
    absolute, controlled = rows[0]["lines"][1][1:]
    assert absolute[-1] == -4 and controlled[-1] == 0
    assert plot.endpoint(-1e-10) == "≈ 0"
    assert plot.endpoint(-0.098) == "-0.09800"
    assert plot.draw("example", rows).startswith(b"\x89PNG")
    d["trials"]["old"]["grades"][0]["pairs"][0]["predicted_issues"] = []
    assert not list(plot.examples(d))


def test_reject_misaligned_or_changed_curves():
    d = data()
    d["training"][1]["clock"][-1] = 4
    with pytest.raises(ValueError, match="clocks"):
        list(plot.examples(d))
    d = data()
    d["training"][1]["models"]["old"]["response"][-1] = 9
    with pytest.raises(ValueError, match="plotted"):
        list(plot.examples(d))
    d = data()
    d["trials"]["fixed"]["grades"][0]["pairs"].clear()
    with pytest.raises(ValueError, match="cohort"):
        list(plot.examples(d))
