"""Keep diagnostic forecasts distinct from training recommendations."""

from base64 import b64decode

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.report_automatic_construction import TASKS, _events, render


def _row(name, val, *, task="cstr-easy", chosen=False, eligible=True):
    _, targets = TASKS[task]
    graph = {
        "variable_types": dict.fromkeys(targets, "differential"),
        "initializers": {
            key: {"mode": "observed_initial", "channel": key} for key in targets
        },
    }
    formula = {
        "equations": {key: f"-k * {key} + 0.123456789" for key in targets},
        "initializers": {},
    }
    return {
        "id": name,
        "task": task,
        "family": "first order",
        "spec": {"graph": graph, "formula": formula, "evidence": {}},
        "parameters": {"k": 1.234567891},
        "reference_nmse": 0.1,
        "training_nmse": 0.08 if chosen else 0.1,
        "validation_nmse": val,
        "per_target_nmse": dict.fromkeys(targets, val),
        "status": "scored",
        "eligible": eligible,
        "chosen": chosen,
        "matched": val <= 0.11,
        "reasons": [] if eligible else ["unresolved <direction>"],
        "features": {},
        "curves": [
            {
                "trajectory_id": f"val_{i:03d}",
                "time": [0.0, 1.0, 2.1],
                "observed": {t: [1.0, 1.1, 1.0] for t in targets},
                "predicted": {t: [1.0, 1.1 + val, 1.0] for t in targets},
            }
            for i in range(2)
        ],
    }


def _write(root, rows):
    return sealed_write(root / "scores.json", {"rows": rows, "frozen_sha256": "f" * 64})


def test_coverage_leader_and_diagnostics_are_separate(tmp_path):
    _write(
        tmp_path,
        [
            _row("primary", 0.105, chosen=True),
            _row("alternative", 0.09),
            _row("rejected", 0.02, eligible=False),
            _row("hidden", 0.001, task="t2-easy", eligible=False),
        ],
    )
    html = render(tmp_path).read_text()
    assert "Training leader</b> · primary" in html
    assert "Best eligible in hindsight</b> · alternative" in html
    assert "Lowest error (diagnostic only)</b> · hidden" in html
    assert "No eligible training recommendation" in html
    assert "Within +10% · 1.05" in html and "Better · 0.9" in html
    assert "unresolved &lt;direction&gt;" in html
    assert html.count("<b>1/2</b>") == 2
    assert "dT/dt = -k * T + 0.12346" in html
    assert "0.123456789" in html and "1.234567891" in html
    assert "k = 1.2346" in html
    assert "Validation RMSE in physical units" in html
    assert f"{0.105 / 2**0.5:.6g}" in html
    assert html.count("val_000, val_001") == 2
    for blob, name in zip(
        html.split("data:image/png;base64,")[1:], ("t2-easy", "cstr-easy"), strict=True
    ):
        image = b64decode(blob.split('"', 1)[0], validate=True)
        assert image.startswith(b"\x89PNG")
        assert image == (tmp_path / f"{name}-validation.png").read_bytes()


def test_no_forecast_and_unsealed_scores(tmp_path):
    row = _row("failed", 1, eligible=False)
    row.update(status="failed", training_nmse=None, validation_nmse=None, curves=[])
    _write(tmp_path, [row])
    assert "No validation forecast" in render(tmp_path).read_text()
    (tmp_path / "scores.json").write_text("{}")
    with pytest.raises(ValueError, match="digest differs"):
        render(tmp_path)


def test_rejects_unearned_match_and_duplicate_training_leader(tmp_path):
    row = _row("one", 0.2, chosen=True)
    _write(tmp_path, [row | {"matched": True}])
    with pytest.raises(ValueError, match="inconsistent reference comparison"):
        render(tmp_path)
    other = tmp_path / "duplicate"
    _write(other, [row, row | {"id": "two"}])
    with pytest.raises(ValueError, match="training choice"):
        render(other)


def test_historical_overlays_and_pointwise_failure(tmp_path):
    row = _row("winner", 0.08, chosen=True, task="cstr-hard")
    row["strict_pointwise_excluded"] = True
    row["features"]["before_fit"] = {
        "superposition": {
            "target": "T",
            "events": ["train_000", "train_001"],
            "time": 2.1,
            "max_error_lower_bound": 0.8,
            "pointwise_tolerance": 0.06,
        }
    }
    assisted = _row("second", 0.1, chosen=True)
    assisted["features"]["validation"] = {"earlier_automatic_nmse": 0.125}
    scores = _write(tmp_path, [row, assisted])
    overlay = tmp_path / "overlays.json"
    sealed_write(
        overlay,
        {
            "scores_sha256": scores["artifact_sha256"],
            "curves": {r["task"]: _row("ref", 0.15)["curves"] for r in [row, assisted]},
            "checks": {
                "cstr-hard": {
                    "by_event": {
                        "val_000": {"selected": 0.08, "historical": 0.05},
                        "val_001": {"selected": 0.08, "historical": 0.15},
                    },
                    "sixteen_substep_nmse": 0.080002,
                }
            },
        },
    )
    page = render(tmp_path, overlay).read_text()
    assert "Historical reference" in page
    assert f"{0.15 / 2**0.5:.6g}" in page
    assert "0.8 K" in page and "0.06 K" in page
    assert "Forecast match only" in page and "Fails pointwise rule" in page
    assert "human assistance" in page and "80.00%" in page
    assert "1 of 2" in page and "0.080002" in page


@pytest.mark.parametrize("defect", ["identity", "observations", "time", "task"])
def test_historical_overlay_requires_same_scores_and_public_events(tmp_path, defect):
    score = _write(tmp_path, [_row("primary", 0.07, chosen=True)])
    curves = _row("old", 0.1)["curves"]
    if defect == "observations":
        curves[0]["observed"]["T"][1] += 0.1
    if defect == "time":
        curves[0]["time"][-1] += 0.2
    overlay = tmp_path / "overlays.json"
    sealed_write(
        overlay,
        {
            "scores_sha256": "bad"
            if defect == "identity"
            else score["artifact_sha256"],
            "curves": {"basin" if defect == "task" else "cstr-easy": curves},
        },
    )
    with pytest.raises(ValueError):
        render(tmp_path, overlay)


@pytest.mark.parametrize("bad", ["split", "observation", "event", "time", "length"])
def test_refuses_incompatible_data(bad):
    rows = [_row("one", 0.01), _row("two", 0.02)]
    curve = rows[1]["curves"][0]
    if bad == "split":
        curve["trajectory_id"] = "test_000"
    if bad == "observation":
        curve["observed"]["T"][0] = 0.0
    if bad == "event":
        rows[1]["curves"].pop()
    if bad == "time":
        curve["time"][-1] = -1.0
    if bad == "length":
        curve["predicted"]["T"].pop()
    with pytest.raises(ValueError):
        _events(rows, ("T",))


def test_omitted_inputs_group_pairs_and_distinguish_measured_jacket():
    from scripts.report_automatic_construction import _paired_scores

    comparison = {
        "from": "train_000",
        "to": "train_001",
        "driver": "Tjf",
        "changed_auxiliaries": ["Tj"],
        "targets": {"T": {"observed": 2, "predicted": 2, "time": 9}},
    }
    report = _paired_scores(
        _row("x", 0.09),
        {
            "by_event": {"val_000": {"selected": 0.09, "historical": 0.1}},
            "ignored_input_pairs": [comparison, comparison | {"to": "train_002"}],
        },
    )
    assert report.count("Training contrasts") == 1
    assert "measured jacket temperature" in report and "train_002" in report
