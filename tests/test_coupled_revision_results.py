"""Every derived count is conditional on a single choice for all events."""

import pytest

from scripts.coupled_revision import results


@pytest.mark.parametrize(
    ("reference", "contender", "numeric", "practical"),
    [
        (0.0001, 0.00005, "lower", "tie"),
        (0.04, 0.041, "higher", "tie"),
        (1.0, 0.85, "lower", "lower"),
        (2.0, 2.5, "higher", "higher"),
        (0.0, 0.0, "equal", "tie"),
    ],
)
def test_two_part_practical_threshold(reference, contender, numeric, practical):
    result = results.compare(reference, contender)
    assert result["numeric"] == numeric
    assert result["practical"] == practical


def test_same_numerical_panel_counts_once():
    numbers = [{"r": 2, "x": 1}, {"r": 2, "x": 1}, {"r": 1, "x": 2}]
    avg = results.grouped(numbers, [1, 1, 2], [("r", "x")])
    assert avg["n"] == 2
    assert avg["means"] == {"r": 1.5, "x": 1.5}
    assert avg["paired"]["x_vs_r"]["practical"] == {"lower": 1, "higher": 1}
    with pytest.raises(ValueError, match="group"):
        results.grouped(numbers, [1], [("r", "x")])


def test_original_error_locations_kept_if_no_longer_flagged():
    case = {
        "curves": [
            {
                "id": "event",
                "observed": {"y": [10, 6, 5]},
                "forecast": {
                    "parent": {"y": [10, 8, 5]},
                    "A": {"y": [10, 7, 5]},
                    "B": {"y": [10, 6, 5]},
                    "C": {"y": [10, 5, 5]},
                },
            }
        ],
        "scales": {"y": 4},
        "parent": {
            "base": {
                "review": {
                    "report": {
                        "repeated": [
                            {
                                "trajectory_id": "event",
                                "target": "y",
                                "index": 1,
                                "time": 4,
                                "kind": "dip",
                                "error": 2,
                            }
                        ]
                    }
                }
            }
        },
        "arms": {},
    }
    assert results.fixed_misses(case)[0]["abs_sd"] == {
        "parent": 0.5,
        "A": 0.25,
        "B": 0,
        "C": 0.25,
    }
    case["curves"][0]["id"] = "wrong"
    with pytest.raises(KeyError):
        results.fixed_misses(case)


def test_portable_gap_rejects_bad_forecasts():
    from scripts.coupled_revision.package import gap

    truth = [{"q": [1, 2, 3]}]
    deviations = {"q": 4}
    assert gap([{"q": [1, 2, 4]}], truth, deviations) == 0.25
    for invalid in ([], [{}], [{"q": [0]}], [{"q": [2, 2, float("nan")]}]):
        with pytest.raises(ValueError):
            gap(invalid, truth, deviations)


def test_text_cannot_modify_the_standalone_viewer_or_csv():
    import json

    from scripts.coupled_revision import package, report

    row = {
        "op": "</script><script>reject()</script>",
        "unsafe": "  =unused",
        "value": -3.0,
    }
    out = report.safe_json(row)
    assert "<" not in out and json.loads(out) == row
    table = package._csv([row])
    assert "'  =unused,-3.0" in table
    with pytest.raises(ValueError, match="columns"):
        package._csv([row, {"other": 1}])


def test_duplicate_rollouts_reference_the_same_full_curve():
    from scripts.coupled_revision.report import _points

    record = {
        "id": "train_x",
        "time": [0, 1],
        "observed": {"q": [1, 3]},
        "forecast": {
            "parent": {"q": [1, 2]},
            "A": {"q": [1, 3]},
            "B": {"q": [1, 2]},
            "C": {"q": [1, 3]},
        },
    }
    view = _points({"curves": [record]})[0]
    assert len(view["forecast"]) == 2
    assert {k: view["forecast"][v] for k, v in view["as"].items()} == record["forecast"]


def test_result_browser_distinguishes_relative_gain_and_worst_event():
    from scripts.coupled_revision.report import examples

    def case(tag, a, b):
        return {
            "tag": tag,
            "pairs": [],
            "summary": {"scores": {"A": sum(a) / len(a), "B": sum(b) / len(b)}},
            "terms": {
                k: {
                    "terms": [],
                    "events": {str(i): {"q": v} for i, v in enumerate(scores)},
                }
                for k, scores in (("A", a), ("B", b), ("C", b))
            },
        }

    a = case("abs", [0.6, 0.2], [0.1, 0.35])
    b = case("frac", [0.002], [0.0001])
    choices = {p["label"]: (p["case"], p["event"]) for p in examples([a, b])}
    assert choices["Largest mean improvement"] == ("abs", "0")
    assert choices["Largest relative gain"] == ("frac", "0")
    assert choices["Largest event loss"] == ("abs", "1")


def test_unresolved_mixed_forecast_is_empty_in_csv_and_does_not_shift_pairs():
    import csv
    import io

    from scripts.coupled_revision import package, report

    p = {
        "on": "b",
        "off": "a",
        "start": 1,
        "target": "out",
        "driver": "source",
        "mandatory": True,
        "observed": 2.0,
        "peak_time": 1.0,
        "rms": 1.0,
        "changed_auxiliaries": ["aux"],
        "adequate": True,
        "predicted": 1.9,
        "rmse": 0.1,
        "direction": "correct",
    }
    group = {"review": {"report": {"contrasts": {"pairs": [p]}}}}
    row = {
        "case": "demo",
        "parent": {"base": group},
        "arms": dict.fromkeys("ABC", group),
    }
    probe = {
        "path": ["source", "out"],
        "target": "out",
        "by_arm": {k: {"unresolved": ["grid"]} for k in results.ARMS},
    }
    data = {"cases": {"demo": {"pairs": [probe]}}}
    csv_rows = list(csv.DictReader(io.StringIO(package.channel_table([row], data))))
    assert len(csv_rows) == 4
    assert all(r["driver_at_off"] == "" and r["unresolved"] == "grid" for r in csv_rows)
    assert report.comparisons(row, [probe])[0]["sensitivity"] == probe["by_arm"]
    with pytest.raises(ValueError, match="Misaligned"):
        report.comparisons(row, [probe | {"target": "another"}])


def test_forecast_never_opens_evidence_or_switches_models(tmp_path, monkeypatch):
    import json
    from zipfile import ZipFile

    from autoformalism.rebuttal.prefit_replay import sealed_read
    from scripts.coupled_revision import package, replay

    parent = {
        "layout": {"initial": ["q"], "covariates": [], "inputs": [], "auxiliaries": []},
        "domains": {"q": "nonnegative"},
    }
    model = replay.export(parent, {"terms": []}, 4)
    archive = tmp_path / "predictions.zip"
    with ZipFile(archive, "w") as z:
        z.writestr(
            "index.json",
            json.dumps({"one": {"models": {"A": model["sha256"], "B": "mismatch"}}}),
        )
        for arm in ("A", "B"):
            z.writestr(f"one/{arm}.json", json.dumps(model))
    requests = [
        {
            "initial": {"q": k},
            "auxiliaries": {},
            "covariates": {},
            "inputs": {},
            "time": [0, 1],
        }
        for k in (1, 2, 3)
    ]
    out = tmp_path / "issued"
    calls = []

    def simulate(item, events):
        assert item == model
        k = events[0]["initial"]["q"]
        calls.append(k)
        if k == 2:
            raise ArithmeticError("Diverged")
        return [{"q": [k, k - 2]}]

    monkeypatch.setattr(replay, "predict", simulate)
    monkeypatch.setattr(package.run, "identity", lambda: {"test": True})
    with pytest.raises(ValueError, match="input-only"):
        package.forecast(archive, "one", "A", [requests[0] | {"labels": [1, 2]}], out)
    with pytest.raises(ValueError, match="Chosen model"):
        package.forecast(archive, "one", "B", requests, out)
    assert not out.exists()
    first = package.forecast(archive, "one", "A", requests, out)
    assert first["issued"] == 2 and first["with_warnings"] == 1
    result = sealed_read(out / "predictions.json")
    assert result["events"][1] == {"status": "failed", "reason": "Diverged"}
    assert result["events"][0]["predicted"]["q"] == [1, -1]
    assert first == package.forecast(archive, "one", "A", requests, out)
    assert calls == [1, 2, 3]
    with pytest.raises(ValueError, match="frozen artifact"):
        package.forecast(archive, "one", "A", requests[1:], out)
