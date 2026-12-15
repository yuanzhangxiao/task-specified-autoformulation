"""Ensure population evaluation uses frozen rates and disjoint scale checks."""

import json

import numpy as np
import pytest

from scripts import lifespan_validation as study


def source(tmp_path, late=80):
    rows = {
        "Canada-pooled": [20, 40, late],
        "Israel-pooled": [5, 10, 20],
        "Israel-1": [17, 19, 21],
    }
    transfer = {
        k: {mode: {"observed": v} for mode in ("fixed", "calibrated")}
        for k, v in rows.items()
    }
    data = {"84": {"transfer": transfer}}
    path = tmp_path / "panel.json"
    path.write_text(json.dumps({"families": {"a": data, "b": data}}))
    return path


def test_zero_shot_and_separate_multipliers(tmp_path):
    curve = np.ones(18)
    curve[11:14] = [10, 20, 40]
    before = curve.copy()
    a = study.validate(curve, source(tmp_path))
    assert a["mape"] == a["fixed_60_69_mape"] == 75
    assert a["scaled_60_69_mape"] == 0
    assert a["populations"]["Canada-pooled"]["factor"] == 2
    assert a["populations"]["Israel-pooled"]["factor"] == 0.5
    b = study.validate(curve, source(tmp_path, 160))
    assert b["populations"]["Canada-pooled"]["scaled_60_69"]["predicted"] == [40, 80]
    assert b["scaled_60_69_mape"] == pytest.approx(50 / 4)
    np.testing.assert_array_equal(curve, before)


@pytest.mark.parametrize(
    "rates",
    ([1] * 17, [1] * 17 + [np.inf], [0] * 18, [[1] * 18], ["1"] * 18),
)
def test_invalid_curve_never_opens_archive(tmp_path, rates):
    with pytest.raises(ValueError, match="positive"):
        study.validate(rates, tmp_path / "missing.json")


def test_disagreeing_or_missing_archived_cells(tmp_path):
    path = source(tmp_path)
    panel = json.loads(path.read_text())
    transfer = panel["families"]["b"]["84"]["transfer"]
    transfer["Canada-pooled"]["fixed"]["observed"][0] = 1
    path.write_text(json.dumps(panel))
    with pytest.raises(ValueError, match="Inconsistent"):
        study.validate([1] * 18, path)
    del transfer["Canada-pooled"]
    path.write_text(json.dumps(panel))
    with pytest.raises(ValueError, match="Incomplete"):
        study.validate([1] * 18, path)


def test_resume_binds_curves_before_validation(tmp_path):
    path = tmp_path / "panel.json"
    folder = tmp_path / "validation"
    curves = {"trial": [10] * 18}
    with pytest.raises(FileNotFoundError):
        study.run(curves, path, folder)
    assert json.loads((folder / "locked.json").read_text())["rates"] == curves
    with pytest.raises(ValueError, match="Changed frozen"):
        study.run({"new": [1] * 18}, path, folder)
    first = study.run(curves, source(tmp_path), folder)
    assert first == study.run(curves, path, folder)
    assert first["models"]["trial"] == study.validate(curves["trial"], path)
    with pytest.raises(ValueError, match="Changed frozen"):
        study.run(curves, source(tmp_path, 160), folder)


def test_seer_infant_alignment_and_lock(tmp_path):
    from scripts import lifespan_seer as us

    path = tmp_path / "observations"
    path.write_text("unverified")
    with pytest.raises(ValueError):
        us.observed(path)
    with pytest.raises(ValueError):
        us.predictions(path, 18)
    path.write_text('{"a":[1],"a":[2]}')
    with pytest.raises(ValueError):
        us.predictions(path, 1)
    observations = [9.0, 4.0] + [float(g) for g in range(6, 23)]
    frozen = [5.0, *observations[2:]]
    scores = us.evaluate(observations, frozen, observations[:2])
    assert scores["mape_19"] == 0 and scores["mape_25_84"] == 0
    assert scores["mape_18_range"][0] == 0
    with pytest.raises(ValueError):
        us.evaluate(observations, frozen, [3.0, 1.0])
