"""Cover duplicate curves, failed forecasts and the report's sealed inputs."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_cstr_20b_forecasts as report


def example():
    models = {
        "positive": {
            "kind": "proposal",
            "label": "h > 0",
            "seeds": ["101"],
            "equation": "dT/dt = q",
            "parameters": {"q": 1},
        },
        "signed": {"kind": "proposal", "label": "signed", "equation": "dT/dt = q"},
        "ref": {"kind": "algorithm", "label": "Algorithm <control>", "equation": "T'"},
    }
    row = {
        "time": [0, 1, 2],
        "observed": [365, 367, 365],
        "predictions": {"positive": [365, 366, 365], "signed": [365, 366, 365.00002]},
        "scores": {
            "positive": {"nmse": 0.1, "joint_pass": False},
            "signed": {"nmse": 0.1, "joint_pass": False},
            "ref": {"error": "integration failed"},
        },
    }
    return models, {"validation": {"val_000": row}}


def test_render_escapes_labels_and_shares_visually_identical_curves(tmp_path):
    models, panels = example()
    evaluation = sealed_write(tmp_path / "evaluation.json", {"panels": panels})
    sealed_write(
        tmp_path / "summary.json",
        {"evaluation": evaluation["artifact_sha256"], "arms": models, "metadata": {}},
    )
    markup = report.render_frozen(tmp_path).read_text()
    assert "Algorithm &lt;control&gt;" in markup
    assert "Overlapping forecasts (h &gt; 0, signed)" in markup
    assert "0.57735" in markup
    for name in ("validation-trajectories", "validation-full-range"):
        assert (
            (tmp_path / "figures" / f"{name}.png").read_bytes().startswith(b"\x89PNG")
        )


def test_refuse_inconsistent_event_scores_or_receipts(tmp_path):
    models, panels = example()
    row = panels["validation"]["val_000"]
    row["predictions"]["signed"] = [1]
    with pytest.raises(ValueError, match="Invalid forecast"):
        report.render(tmp_path, models, panels)
    row["predictions"]["signed"] = [365, 365, 365]
    row["scores"]["signed"]["rmse_K"] = 123
    with pytest.raises(ValueError, match="RMSE differs"):
        report.render(tmp_path, models, panels)
    sealed_write(tmp_path / "evaluation.json", {"panels": panels})
    sealed_write(tmp_path / "summary.json", {"evaluation": "other", "arms": models})
    with pytest.raises(ValueError, match="receipts differ"):
        report.render_frozen(tmp_path)


def test_archived_controls_print_physical_terms():
    model = {
        "equation": "contrast(C,Cf)+increment(C)",
        "kind": "algorithm",
        "parameters": {"contrast(C,Cf)": -2, "increment(C)": -3},
    }
    equation = report._equation(model)
    assert "(C - Cf)" in equation and "dC/dt" in equation
