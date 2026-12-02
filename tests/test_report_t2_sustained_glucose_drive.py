"""Check the plotted and audited ODE interventions use actual omitted curves."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import check_t2_sustained_glucose_drive as check
from scripts import report_t2_sustained_glucose_drive as report
from tests.test_t2_paired_peak_delay_fits import fixture


def test_joint_endpoint_audit_preserves_upstream_glucose_and_validates_receipt():
    row, ref = fixture()
    ep = check.previous.primary.fits.fit(ref, [row], "secretion", budget=1) | {
        "drive": "combined"
    }
    ep["parameters"].update(
        i_egp=0.0, i_offset=-4.0, i_glucose=1.0, i_meal=2.0, g_meal=1.0
    )
    held = row | {"trajectory_id": "train_fresh"}
    y = check.fits.predict(ep, held)
    var = {k: v**2 for k, v in ep["reference"]["scales"].items()}
    with pytest.raises(ValueError, match="omitted"):
        check.basal_term_effects(ep, row, var, y)
    with pytest.raises(AssertionError):
        check.basal_term_effects(ep, held, var, y | {"I": y["I"] + 1.0})
    result = check.basal_term_effects(ep, held, var, y)
    assert result["both"]["insulin_max_effect"] == 0
    assert all(result[k]["insulin_max_effect"] > 0 for k in result if k != "both")


def test_report_rejects_wrong_fold_and_renders_paired_figures(tmp_path):
    decisions = {"fold0": {"assessment_ids": ["train_001"]}}
    sealed_write(
        tmp_path / "curves/omitted/train_001.json",
        {
            "inputs": {"choices": "id", "fold": "fold1", "event": "train_001"},
            "value": {},
        },
    )
    with pytest.raises(ValueError, match="omitted curve"):
        report._read_curves(tmp_path, {"choices": "id", "decisions": decisions})
    t = np.arange(20.0)
    curves = {}
    for i in report.EXAMPLES:
        curves[i] = {
            "time": t,
            "inputs": {report.MEAL: t * 0},
            "observed": {"I": t},
            "predictions": {
                f"{family}_{mode}": {"I": t + 1}
                for family in ("absorption", "secretion")
                for mode in ("gated", "combined")
            },
        }
    path = tmp_path / "curves.png"
    report.forecast_figure(curves, "I", ("gated", "combined"), path)
    assert path.read_bytes().startswith(b"\x89PNG")
