"""The paired study chooses on design, separates input effects and keeps failures."""

import csv
import io

import pytest

from autoformalism.staged_topology import content_hash
from scripts.forecast_all import paired_inputs as pairs
from scripts.forecast_all import paired_score as score


def _row(i, u, start=2, aux=0):
    return {
        "trajectory_id": i,
        "time": [0, 1, 2],
        "inputs": {"driver": [3, u, u], "other": [1, 1, 1]},
        "targets": {"output": [start, start + 1, start + u]},
        "auxiliaries": {"z": [0, aux, aux]},
        "covariates": {"x": 1},
    }


def _rows():
    return [_row("a", 5, aux=1), _row("b", 3), _row("c", 3, 4), _row("d", 3, 5)]


def test_pair_discovery_excludes_all_matching_events_and_no_outcomes():
    rows = [*_rows(), _row("e", 3, aux=1)]
    designs = pairs._designs(rows)
    (case,) = pairs.discover(designs)
    assert case == {
        "event": "a",
        "driver": "driver",
        "value": 3,
        "retain": ["c", "d"],
        "controls": {"b": ["z"], "e": []},
        "status": "ready",
    }
    rows[1]["targets"]["output"][1:] = [9999, -10]
    assert pairs.discover(pairs._designs(rows[::-1])) == [case]
    changed, reset, b, e = pairs.requests(designs, case)
    assert reset == e and reset["auxiliaries"] == changed["auxiliaries"]
    assert b != reset
    assert changed["inputs"]["driver"] == [3, 5, 5]
    assert designs["a"] == changed


def test_exclude_changed_design_or_undersized_complement():
    rows = _rows()
    assert pairs.discover(pairs._designs(rows[:3]))[0]["status"] == "too_few_remaining"
    for key, other in (("time", [0, 2, 4]), ("covariates", {"x": -2})):
        alt = [rows[0], rows[1] | {key: other}, *rows[2:]]
        assert pairs.discover(pairs._designs(alt))[0]["status"] == "no_control"
    rows[1]["inputs"]["other"][2] = 0
    assert pairs.discover(pairs._designs(rows))[0]["status"] == "no_control"
    assert pairs.discover(pairs._designs([*_rows(), _row("e", 4)])) == []


def test_fail_closed_on_labels_roles_or_order():
    a = pairs._designs(_rows())
    (case,) = pairs.discover(a)
    designs = pairs.requests(a, case)
    panel = {
        "recommendation": "id",
        "forecasts": [{"design": content_hash(r)} for r in designs],
    }
    pairs.validate(panel, "id", designs)
    with pytest.raises(ValueError, match="order"):
        pairs.validate(panel, "id", designs[::-1])
    with pytest.raises(ValueError, match="order"):
        pairs.validate(panel, "changed", designs)
    with pytest.raises(ValueError, match="Repeated"):
        pairs._designs([*_rows(), _rows()[0]])
    with pytest.raises(ValueError, match="Only forecast"):
        pairs.discover(a | {"a": a["a"] | {"targets": {}}})
    with pytest.raises(ValueError, match="roles"):
        pairs.discover(a | {"a": a["a"] | {"auxiliaries": {}}})
    with pytest.raises(ValueError, match="Missing"):
        pairs.discover({})


def test_norm_and_attribution_include_only_after_first_input_change():
    result = score.contrast(
        [1, 3, 5, 7], 2, [10, -12, -3, 3], [0, 0, 1, 4], [0, 0, 3, 2], [0, 0, 4, 0]
    )
    assert result["time"] == 5 and result["start"] == 5
    assert result["observed"] == result["predicted"] == -3
    assert result["input_only"] == -2 and result["auxiliary_only"] == -1
    assert result["predicted_peak_time"] == 7
    assert result["relative_error"] == pytest.approx(1 / 18**0.5)
    z = [0, 0]
    assert score.contrast([0, 1], 1, z, z, z, z)["relative_error"] is None
    with pytest.raises(ValueError, match="Misaligned"):
        score.contrast([0, 1], 1, z, z, z, [1])


def _issued(method, trajectory):
    return {
        "method": method,
        "support": {"unvaried_in_training": ["driver"]},
        "attempts": {
            method: {
                "status": "forecast",
                "predicted": {"output": trajectory},
                "warnings": [],
            }
        },
    }


def test_event_score_kept_but_no_attribution_on_change_of_method():
    rows = _rows()
    case = pairs.discover(pairs._designs(rows))[0] | {"packet": "test"}
    arm = {
        "forecasts": [
            _issued("first", [2, 3, 7]),
            _issued("other", [2, 3, 7]),
            _issued("first", [2, 3, 5]),
        ]
    }
    (r,) = score.assess(case, rows, arm, "omitted")
    assert r["event_nmse"] == r["control_nmse"] == 0
    assert r["comparison"] == "changed_method" and "observed" not in r
    arm["forecasts"][1] = _issued("first", [2, 3, 6])
    (r,) = score.assess(case, rows, arm, "included")
    assert r["input_only"] == r["auxiliary_only"] == 1
    assert r["predicted"] == r["observed"] == 2
    case["controls"]["b"] = []
    with pytest.raises(ValueError, match="Identical requests"):
        score.assess(case, rows, arm, "omitted")


def test_output_resumes_when_control_absent_or_fallback_changes(tmp_path, monkeypatch):
    rows = _rows()
    case = pairs.discover(pairs._designs(rows))[0] | {"packet": "test"}
    lock = {"artifact_sha256": "id"}
    a = _issued("first", [2, 3, 7])
    b = _issued("second", [2, 3, 7])
    data = [
        (case, rows, {"forecasts": [a, b, a]}, "omitted"),
        (case, rows, {"forecasts": [a, a, a]}, "included"),
    ]
    monkeypatch.setattr(
        score,
        "verified",
        lambda *args: (
            lock,
            {"cases": {"0": case}, "packets": ["test"], "public": {"test": "fake"}},
            data,
        ),
    )

    def run():
        return score.run(tmp_path, None, None, None, [])

    original = run()
    assert original == run()
    result = list(csv.DictReader(io.StringIO((tmp_path / "responses.csv").read_text())))
    assert (
        len(result) == 2
        and result[0]["observed"] == ""
        and result[1]["observed"] == "2.0"
    )
    lock["artifact_sha256"] = "new"
    with pytest.raises(ValueError, match="frozen artifact differs"):
        run()


def test_permitted_figure_resume_preserves_scope(tmp_path):
    pytest.importorskip("matplotlib")
    from scripts.forecast_all import paired_figure as figure
    data = {
        "time": [0, 1],
        "event": "a",
        "control": "b",
        "n": 5,
        "retained": 3,
        "omitted": None,
        "curves": {
            "x": {
                "observed": [1, 2],
                "omitted": [1, 1],
                "included": [1, 2],
                "contrast": [0, 1],
                "omitted_response": [0, 0],
                "included_response": [0, 1],
            }
        },
    }
    path = figure.render(tmp_path, data, "Pair", {}, "Minutes")
    assert path.read_bytes().startswith(b"\x89PNG")
    assert figure.render(tmp_path, data, "Pair", {}, "Minutes") == path
    with pytest.raises(ValueError, match="frozen artifact differs"):
        figure.render(tmp_path, data, "Different", {}, "Minutes")
