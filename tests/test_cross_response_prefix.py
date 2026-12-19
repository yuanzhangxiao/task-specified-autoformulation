"""Only a time grid, the permitted prefixes and fixed covariates enter each fit."""

import copy

import pytest

from scripts.cross_response import prefix


def short_event():
    return {
        "time": [10, 10.5, 11, 12, 14],
        "inputs": {"a": [0, 1, 2, 3, 4]},
        "auxiliaries": {"x": [4, 3, 2, 1, 0]},
        "targets": {"y": [5, 6, 7, 8, 9]},
        "covariates": {"c": 3},
        "trajectory_id": "train_001",
    }


def test_cuts_use_time_and_hide_every_future_value():
    row = short_event()
    other = copy.deepcopy(row)
    for k in ("inputs", "targets", "auxiliaries"):
        for a in other[k].values():
            a[3:] = [20, 900]
    assert prefix.crop(row, 4) == prefix.crop(other, 4)
    assert prefix.crop(row, 2) != prefix.crop(other, 2)
    assert prefix.crop(row, 4)["time"] == [10, 10.5, 11]
    assert prefix.crop(row, 2)["targets"]["y"] == [5, 6, 7, 8]
    assert len(row["time"]) == 5
    with pytest.raises(ValueError, match="fraction"):
        prefix.crop(row, 1)
    row["targets"]["y"].pop()
    with pytest.raises(ValueError, match="Unaligned"):
        prefix.crop(row, 2)


def test_derived_packet_resume(tmp_path):
    dst = tmp_path / "packet"
    sample = prefix.crop(short_event(), 4)
    rows = [sample, sample | {"trajectory_id": "train_002"}]
    prefix.prepare(dst, "test", rows)
    prefix.prepare(dst, "test", rows)
    with pytest.raises(ValueError, match="changed"):
        prefix.prepare(dst, "other", rows)
    with pytest.raises(ValueError, match="outside"):
        prefix.run(dst / "more", dst, 1)


def test_continuations_do_not_score_seen_samples_or_mix_fits():
    from scripts.cross_response import prefix_score as score

    rows = {"a": short_event(), "b": short_event()}
    rows["a"]["targets"]["y"] = [5, 6, 7, 10, 10]
    issued = {
        "a": {
            "registered": {"y": [100, 100, 100, 9, 11]},
            "experimental": {"y": [5, 6, 7, 10, 10]},
        },
        "b": {
            "registered": {"y": [5, 6, 7, 8, 9]},
            "experimental": {"y": [5, 6, 7, 8, 9]},
        },
    }
    pair = {"on": "a", "off": "b"}
    calc = score.metrics(rows, issued, dict.fromkeys(rows, 3), pair)
    assert calc["common"] == 2 and calc["common_samples"] == 4
    assert calc["same_samples"]["y"] == 2
    assert calc["registered"]["errors"]["a"]["y"] == 1.0
    assert calc["experimental"]["pooled_rmse"]["y"] == 0.0
    diff = calc["registered"]["pair"]["targets"]["y"]
    assert diff["peak_withheld"] and diff["time"] == 12
    assert diff["forecast_at_peak"] == 1.0
    issue = score.metrics(rows, issued, dict.fromkeys(rows, 4), pair)
    assert issue["registered"]["pair"]["targets"]["y"]["forecast_at_peak"] is None
    issued["a"]["experimental"] = "failed"
    fail = score.metrics(rows, issued, dict.fromkeys(rows, 3), pair)
    assert fail["experimental"]["pair"] == {"available": False}
    assert fail["registered"]["common_rmse"]["y"] == 0.0
    assert fail["experimental"]["status"] == {"issued": 1, "failed": 1}
    with pytest.raises(ValueError, match="Incomplete"):
        score.metrics(rows, {"b": issued["b"]}, dict.fromkeys(rows, 3), pair)


def test_guard_failure_never_substitutes_the_parent(monkeypatch, tmp_path):
    from scripts.cross_response import prefix_score as score

    def broken(fit, events):
        assert "targets" not in events[0]
        raise ValueError("outside domain")

    monkeypatch.setattr(score.api, "predict", broken)
    monkeypatch.setattr(
        score.research,
        "predict",
        lambda f, e: {"predictions": [{"q": [1.0]}], "report": "known"},
    )
    fit = {
        "registered_route": "warning",
        "choice": "a",
        "disclosure": "known",
        "config": {"packet": "packet"},
    }
    item = score._predict(tmp_path, short_event(), fit)
    assert item["experimental"] == "failed" and item["registered"] == {"q": [1.0]}
    assert item["reason"] == "outside domain"
    fit["disclosure"] = "other"
    with pytest.raises(ValueError, match="identity"):
        score._predict(tmp_path, short_event(), fit)
