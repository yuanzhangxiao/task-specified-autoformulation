"""The model register contains only the precommitted, single selected fit."""

import csv

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.function_comparison import entries


def test_exported_model_is_independent_of_budget_name(tmp_path):
    packet = tmp_path / "packet_0123456789abcdef"
    base = {
        "primary": "revision",
        "packet": packet.name,
        "settings": {},
        "inputs": {"training": {}},
        ids.DIGEST: "p",
        "strategies": {
            "revision": {
                "forecast": "choice",
                "selected": {
                    "choice": {"fit": {"result": {"issues": [], "theta": [1.0]}}}
                },
            }
        },
    }
    commit = "a" * 40
    rows = [
        entries.emit(tmp_path, commit, "demo.s0." + budget, packet, base)
        for budget in ("published", "common")
    ]
    assert rows[0]["sha256"] == rows[1]["sha256"]
    failure = entries.emit(tmp_path, commit, "other", packet, base, eligible=False)
    pin = failure["sha256"]
    assert ids.read(tmp_path / "models" / (pin + ".json"), pin)["fit"] is None
    assert pin != rows[0]["sha256"]
    result = entries._finalize(tmp_path, "roster", commit, rows, {}, "proof")
    assert result["rows"] == 2 and result["methods"] == 2
    assert (
        entries._finalize(tmp_path, "roster", commit, rows[::-1], {}, "proof") == result
    )
    with (tmp_path / "roster.csv").open() as f:
        records = list(csv.DictReader(f))
        assert (
            records[0]["entry"] == "demo.s0.common" and commit in records[0]["program"]
        )
    with pytest.raises(ValueError):
        entries._finalize(tmp_path, "roster", commit, rows + rows, {}, "proof")
    with pytest.raises(ValueError):
        entries._finalize(
            tmp_path,
            "roster",
            commit,
            [rows[0], rows[1] | {"packet": "different"}],
            {},
            "proof",
        )
    with pytest.raises(ValueError):
        entries.program("bad", "x")
    with pytest.raises(ValueError):
        entries.program(commit, "$(touch something)")
