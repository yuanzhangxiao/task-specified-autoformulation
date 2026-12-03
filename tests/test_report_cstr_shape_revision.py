"""The shape-revision report preserves all assessed events and frozen model choices."""

import pytest

from scripts.report_cstr_shape_revision import _plot_events


def test_plot_preserves_event_grids(tmp_path):
    grid = {
        "time": [0, 1, 3],
        "observed": [352, 360, 350],
        "predictions": {"original": [352, 352, 353], "new": [352, 359, 351]},
    }
    labels = {"original": "Parent", "new": "Selected"}
    path = tmp_path / "plot.png"
    _plot_events(path, {"train_001": grid}, labels)
    assert path.read_bytes().startswith(b"\x89PNG")
    grid["predictions"]["new"] = [352, 351]
    with pytest.raises(ValueError, match="Invalid forecast series"):
        _plot_events(path, {"train_001": grid}, labels)


def test_scorer_refuses_missing_summary(tmp_path):
    from scripts.report_cstr_shape_revision import render

    with pytest.raises(FileNotFoundError):
        render(tmp_path)


def test_report_distinguishes_retained_parent_and_failed_validation(tmp_path):
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from scripts.report_cstr_shape_revision import render

    parents = {"parent": "incumbent", "selected": "incumbent"}
    s = {
        "features": {"excursion": False, "turn_timing": None},
        "joint_pass": False,
        "nmse": 0.12,
    }
    e = {
        "time": [0.0, 1.0, 2.0],
        "observed": [350.0, 351.0, 350.5],
        "predictions": {"incumbent": [350.0, 350.1, 350.2]},
        "scores": {"incumbent": s},
    }
    reference = sealed_write(
        tmp_path / "plan.json",
        {
            "protocol": "synthetic",
            "qualification_rule": "All shape checks required.",
            "features": {"timing_tolerance_duration": 0.05},
            "budget": {"equation_edits": 2},
            "allocation": "Fit two equations.",
        },
    )
    d = {
        **parents,
        "diagnosis": {
            "status": "no_repeated_failure",
            "target": None,
            "feature": None,
            "failures": [],
        },
        "internal": {"discovery": {"train_001": e}, "confirmation": {"train_002": e}},
        "confirmation": {
            "selected": "incumbent",
            "comparisons": {},
            "reason": "no_repeated_failure",
        },
        "nomination": {"advanced": [], "ranking": []},
        "models": {"incumbent": {}},
        "deployment": {"confirmed": "incumbent"},
        "fit_receipts": [],
        "inventory": {"incumbent": {"equation": "T' = a(Tf - T)"}},
    }
    decision = sealed_write(
        tmp_path / "decision.json", {"plan": reference["artifact_sha256"], **d}
    )
    forecasts = sealed_write(
        tmp_path / "forecasts.json",
        {
            "decision": decision["artifact_sha256"],
            "events": {
                "val_001": {
                    "time": e["time"],
                    "predictions": e["predictions"],
                    "errors": {},
                }
            },
        },
    )
    sealed_write(
        tmp_path / "summary.json",
        {
            **parents,
            "test_data_opened": False,
            "qualification": {"qualified": False},
            "plan": reference["artifact_sha256"],
            "decision": decision["artifact_sha256"],
            "forecasts": forecasts["artifact_sha256"],
            "validation": {"val_001": e},
        },
    )
    doc = render(tmp_path).read_text()
    assert "retained the original model" in doc
    assert "missed the registered qualification criteria" in doc
    assert "Peak-to-trough range" in doc and "0.12" in doc
    assert len(list((tmp_path / "figures").glob("*.png"))) == 3
    (tmp_path / "forecasts.json").write_text("{}")
    with pytest.raises(ValueError, match="digest differs"):
        render(tmp_path)


def test_compares_matched_policies_and_identifies_training_challenger():
    from scripts.report_cstr_shape_revision import _display_ids, _paired_policies

    comp = {
        "selected": "incumbent",
        "confirmation": {
            "comparisons": {
                "kinetic": {"fixed_events": ["train_003"], "lost": ["one"]},
                "other": {"fixed_events": [], "lost": []},
            }
        },
    }
    d = {
        "parent": "incumbent",
        "selected": "stock",
        "inventory": {k: {"equation": k} for k in ("incumbent", "kinetic", "other")},
        "policies": {"inherited": comp, "extended": {"selected": "stock"}},
    }
    events = {"train_003": {"scores": {k: {"nmse": 0.2} for k in ("kinetic", "other")}}}
    score = {"mean_nmse": 0.2, "joint_passes": 1, "events": 4}
    summary = {
        "policies": {
            k: {
                "selected": v["selected"],
                "confirmation": score,
                "validation": score,
                "qualified": False,
            }
            for k, v in d["policies"].items()
        }
    }
    html = _paired_policies(summary, d, events)
    assert "inherited-family structural challenger <code>kinetic</code>" in html
    assert "kinetic" in _display_ids(d, "confirmation", events)
    assert "kinetic" not in _display_ids(d, "validation", events)
