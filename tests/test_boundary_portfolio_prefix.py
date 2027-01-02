"""History tests distinguish mathematical causal response from forecast service."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.boundary_portfolio import prefix, recheck


def design():
    return {
        str(i): {
            "time": [0.0, 0.5, 1.0, 2.0],
            "initial": {"z": 1},
            "covariates": {},
            "inputs": {"q": [0, 0, i // 2, 0]},
            "auxiliaries": {"r": [1, 1, 1, i % 2]},
        }
        for i in range(4)
    }


def test_measure_history_deviation_before_command_change():
    batch = design()
    actual = {"z": [[1, 2, 3, 5 + i] for i in range(4)]}
    predicted = {
        str(i): {
            "forecast": {
                "served": "main" if i else "support",
                "curve": {"targets": {"z": [1, 2 if i else 3, 3, 6]}},
            }
        }
        for i in range(4)
    }
    entries = prefix.audit(batch, actual, predicted, {"z": 4}, "main")
    assert [v["shared"] for v in entries] == [2, 2, 3, 3]
    assert [v["forecast_sd"] for v in entries] == [0.5, 0, 0.5, 0]
    assert all(v["reference_sd"] == 0 for v in entries)
    assert [v["service"] for v in entries] == ["mixed", "primary", "mixed", "primary"]
    first = batch["1"] | {"auxiliaries": {"r": [0, 0, 0, 0]}}
    assert prefix.shared(first, batch["0"]) == 0
    assert prefix.gap({"z": [1]}, {"z": [2]}, 0, {"z": 2}) is None


def test_unmatched_starts_and_nonfinite_values_rejected():
    batch = design()
    assert prefix.shared(batch["0"], batch["0"]) == 4
    with pytest.raises(ValueError):
        prefix.shared(batch["0"], batch["1"] | {"initial": {"z": 1.5}})
    with pytest.raises(ValueError):
        prefix.shared(batch["0"], batch["1"] | {"inputs": {"q": [2]}})
    with pytest.raises(ValueError):
        prefix.gap({"z": [0, 1]}, {"z": [0, float("nan")]}, 2, {"z": 2})
    with pytest.raises(ValueError):
        prefix.gap({"z": [1]}, {"z": [2]}, 2, {"z": 2})


def test_no_shift_credit_for_an_alternate_delivery(monkeypatch):
    problem = SimpleNamespace(rows=[{"targets": {"p": [1.0, 3.0]}}])

    batch = design()

    def record(x, name):
        return {
            "forecast": {"served": name, "curve": {"targets": {"p": [1, 2, 3, 4 + x]}}}
        }

    old = {i: record(0, "left") for i in batch}
    changed = {
        i: record(10 if i == "2" else 4, "backup" if i == "2" else "right")
        for i in batch
    }
    monkeypatch.setattr(
        prefix.confirm, "movement", lambda *args: {"displacement_error_sd": 0.0}
    )
    rows = prefix.verify_shift(problem, batch, {}, old, changed, "left", "right")
    assert [r["max_effect_error_sd"] for r in rows] == [0, 0, None, 0]
    assert [r["both_primary"] for r in rows] == [True, True, False, True]


def test_recount_requires_registered_source(tmp_path):
    with pytest.raises((OSError, ValueError)):
        recheck.run(tmp_path, tmp_path, "0" * 64, tmp_path / "dest", "continued")
    assert not (tmp_path / "dest").exists()
