"""Coverage and negative controls for scoring, replay and aggregation."""

from __future__ import annotations

from copy import deepcopy
from math import sqrt

import pytest

from autoformalism.staged_topology import content_hash
from scripts.formal_ablations import audit, cohort, evaluate, reconstruction, source
from scripts.formal_evaluation import identity as ids


def test_training_seal_requires_every_control_and_distinct_model_ids(tmp_path):
    arms = {k: {"method": k} for k in evaluate.policies()}
    version = {
        "arms": arms,
        "source": cohort.design.controls()["primary_method"],
        "code": cohort._identity(),
    }
    root = tmp_path / "ready"
    root.mkdir()
    receipt = ids.write(root / "training.json", version)
    assert cohort._read_cohort(root, receipt[ids.DIGEST]) == receipt
    for i, update in enumerate(
        [{"other": {}}, arms | {"parent": {"method": "frozen"}}]
    ):
        dest = tmp_path / str(i)
        dest.mkdir()
        bad = ids.write(dest / "training.json", version | {"arms": update})
        with pytest.raises(ValueError):
            cohort._read_cohort(dest, bad[ids.DIGEST])


def test_sample_weights_and_altered_event_detection():
    truth = [{"event": "e", "targets": {"p": [3, 5, 7]}}]
    assert audit.scales(truth)["p"] == pytest.approx(sqrt(8 / 3))
    # The deliberately wrong initial value is excluded.
    assert audit.loss([30, 7, 5], truth[0]["targets"]["p"], 2) == (2, 1)
    item = {"scales": {"p": 2}, "panel": "z", "binding": {"names": {"x": "p"}}}
    raw = [{"predicted": {"x": [30, 7, 5]}, "model": "m", "fallback": False}]
    row = {
        "event": "e",
        "predicted": {"p": [30, 7, 5]},
        "model": "m",
        "fallback": False,
        "status": "forecast",
        "rmse": {"p": 2},
        "nmse": 1,
        "per_target": {"p": 1},
    }
    result = {
        "events": [row],
        "panel": "z",
        "prediction_receipts": content_hash(raw),
        "scales": {"p": 2},
        "summary": {"mean": 1},
        "per_target": {"p": 1},
    }
    assert (
        audit.check_task(item, result, raw, truth, {"p": 2})["post_initial_samples"]
        == 2
    )
    altered = deepcopy(result)
    altered["events"][0]["predicted"]["p"][1] = 0
    for bad in [
        altered,
        result | {"per_target": {"p": 0}},
        result | {"events": []},
        result | {"prediction_receipts": "unsealed"},
    ]:
        with pytest.raises(ValueError):
            audit.check_task(item, bad, raw, truth, {"p": 2})
    for obs, scale in [([1], 1), ([1, 1, 1], 1), ([1, 1], 0)]:
        with pytest.raises(ValueError):
            audit.loss([1, 1], obs, scale)


def test_one_vote_per_numerical_panel():
    assert audit.mean_by_group([("p", 2), ("p", 4), ("q", 9)]) == 6


def test_replay_reuse_requires_identical_schedules_fits_and_predictions():
    original = {"base": "d", "revision": "r1", "primary": {"point": [1]}}
    task = {"binding": {"selection": "s", "names": {"y": "x"}}, "scales": {"x": 1}}
    ref = reconstruction.equivalent(original, task, ["q"], ["p"])
    assert ref == reconstruction.equivalent(
        original | {"revision": "r2"}, task, ["q"], ["p"]
    )
    assert ref != reconstruction.equivalent(
        original | {"primary": None}, task, ["q"], ["p"]
    )
    assert ref != reconstruction.equivalent(original, task, [], ["p"])
    assert ref != reconstruction.equivalent(original, task, ["q"], ["v"])
    table = {"first": {"a": {"token": "t", "model": "m"}}}
    reconstruction._confirm(table, {"t": {"model": "m"}})
    for invalid in ({}, {"t": {"model": "z"}}):
        with pytest.raises(ValueError):
            reconstruction._confirm(table, invalid)


def test_source_selection_checks_equation_identity():
    assert source.policy("first_combined") == (0, "combined")
    with pytest.raises(ValueError):
        source.policy("random")
    term = {"operation": "T"}
    menu = {
        "20b": [{"term": term}, None, None],
        "bank": [],
        "label": "e",
        "physical": "e",
        "ask": True,
        "active": 1,
        "novel": 0,
        "status": "valid",
    }
    slots = [
        {
            "tag": f"expand1-slot{j}",
            "audits": [],
            "calls": 0,
            "term": term if j == 5 else None,
        }
        for j in [5, 6, 7]
    ]
    result = {
        ids.DIGEST: "s",
        "prefix": {"slots": slots},
        "result": {"rule": {"model": {"terms": [term]}}},
    }
    assert source.details(menu, "20b", 1, result)["fits"][0]["retained"]
    slots.reverse()
    with pytest.raises(ValueError):
        source.details(menu, "20b", 1, result)
