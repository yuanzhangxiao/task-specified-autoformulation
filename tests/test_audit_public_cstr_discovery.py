"""The CSTR discovery audit separates coefficient ties, signs and forecasting."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.audit_public_cstr_discovery import (
    assess_balance,
    render_report,
    training_diagnostics,
)


def term(kind, weight, *channels):
    return {"kind": kind, "channels": list(channels), "coefficient": weight}


def balance():
    return [
        term("contrast", -1, "T", "Tf"),
        term("contrast", 2, "Tj", "T"),
        term("contrast", 3, "Cf", "C"),
        term("increment", -4, "C"),
    ]


def test_expanded_or_reversed_equations_have_distinct_symbolic_provenance():
    tied = assess_balance(balance())
    assert tied["same_linear_family"] and tied["positive_balance_signs"]
    assert tied["fitted_within_one_percent"]
    expanded = [
        term("level", 1, "Tf"),
        term("level", -3, "T"),
        term("level", 2, "Tj"),
        term("level", 3, "Cf"),
        term("level", -2.995, "C"),
        term("increment", -4, "C"),
    ]
    a = assess_balance(expanded)
    assert a["fitted_within_one_percent"]
    assert a["contains_full_linear_family"] and not a["same_linear_family"]
    assert a["relative_stock_tie_error"] == pytest.approx(0.005 / 3)
    outside = assess_balance([*balance(), term("level", 0.001, "Tjf")])
    assert outside["outside_terms"] == {"Tjf": 0.001}
    assert not outside["fitted_within_one_percent"]


def test_controls_missing_effect_and_reversed_increment():
    omitted = assess_balance(balance()[:-1])
    assert omitted["symbolic_family"] == "restricted subfamily of balance"
    wrong = assess_balance([*balance()[:-1], term("increment", 4, "C")])
    assert wrong["same_linear_family"] and not wrong["positive_balance_signs"]
    assert not wrong["fitted_within_one_percent"]
    jacket = assess_balance([*balance()[:-1], term("increment", -4, "Tj")])
    assert not jacket["contains_full_linear_family"]
    assert jacket["outside_terms"] == {"d(Tj)": -4}
    with pytest.raises(ValueError):
        assess_balance([term("contrast", 1, "C", "C")])
    with pytest.raises(ValueError, match="Finite"):
        assess_balance([term("level", np.inf, "C")])


def test_observational_equivalence_under_collinearity_is_not_recovery():
    # A linear jacket schedule has exactly the same increments as the measured stock.
    t = np.arange(20, dtype=float)
    row = SimpleNamespace(
        trajectory_id="train_001",
        time=t,
        inputs={"Tf": 300 + t * t, "Cf": np.sin(t) + 2},
        targets={"T": t + 345},
        auxiliaries={"C": 6 + t, "Tj": t + 320},
    )
    alternate = [*balance()[:-1], term("increment", -4, "Tj")]
    evidence = training_diagnostics(alternate, [row])
    assert evidence["relative_integral_discrepancy"] < 1e-11
    assert not assess_balance(alternate)["contains_full_linear_family"]
    row.trajectory_id = "val_001"
    with pytest.raises(ValueError, match="training"):
        training_diagnostics(alternate, [row])


def test_report_plots_each_event_and_escapes_arm_text(tmp_path):
    arm = {"algorithm": {"terms": balance(), "status": "frozen", "label": "A < B"}}
    e = {
        "time": [0, 1],
        "observed": [300, 305],
        "predictions": {"algorithm": [300, 304]},
        "scores": {"algorithm": {"joint_pass": False, "nmse": 0.1}},
    }
    path = render_report(
        tmp_path,
        arm,
        {
            "confirmation": {"train_001": e},
            "validation": {"val_001": e},
        },
    )
    html = path.read_text()
    assert "A &lt; B" in html
    assert "same four-dimensional family" in html and "0.1" in html
    for split in ("confirmation", "validation"):
        assert (tmp_path / "figures" / f"{split}.png").is_file()


def test_inconsistent_study_receipts_rejected_before_reading_dataset(tmp_path):
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from scripts.audit_public_cstr_discovery import render_frozen

    files = {
        "plan": {},
        "frozen": {"upstream": "other plan", "result": {}},
        "evaluation": {},
        "summary": {},
        "forecasts": {},
    }
    for name, value in files.items():
        sealed_write(tmp_path / f"{name}.json", value)
    with pytest.raises(ValueError, match="receipt chain"):
        render_frozen(tmp_path, tmp_path / "absent")
