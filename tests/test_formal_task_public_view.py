"""Check public labels, equations and output indices in portable reports."""

from copy import deepcopy

import pytest

from autoformalism.research.formal_task import Task
from autoformalism.staged_topology import content_hash
from scripts.formal_tasks import positions, public_view
from tests.test_formal_task import case
from tests.test_graph_release_contrasts import _events


def test_restoring_names_does_not_scramble_peak_features_or_event_ids():
    x, y, u = "channel000001", "channel000002", "channel000003"
    labels = {x: "Z", y: "A", u: "driver"}
    arm = {
        "per_target": {x: 0.1, y: 3.7},
        "events": {x: {x: 0.1, y: 3.7}},
        "shapes": [
            {"output": 0, "tests": {"peak": 2}},
            {"output": 1, "tests": {"peak": 9}},
        ],
        "landmarks": [{"trajectory_id": x, "target": y}],
        "contrasts": {"pairs": [{"off": x, "on": y, "target": y, "driver": u}]},
    }
    copy = deepcopy(arm)
    shown = public_view._stats(arm, labels, [x, y])
    assert shown["events"] == {x: {"A": 3.7, "Z": 0.1}}
    assert shown["landmarks"] == [{"trajectory_id": x, "target": "A"}]
    assert shown["contrasts"]["pairs"][0] == {
        "off": x,
        "on": y,
        "target": "A",
        "driver": "driver",
    }
    assert {v["output"]: v["tests"]["peak"] for v in shown["shapes"]} == {1: 2, 0: 9}
    assert arm == copy
    command = {
        "uses": {},
        "items": {
            "task": [
                {"name": u, "contexts": [{"base": x, "donor": y, "effects": {x: 1}}]}
            ]
        },
    }
    view = public_view.probes(command, {"task": {"details": {"public_names": labels}}})
    assert view["items"]["task"][0] == {
        "name": "driver",
        "contexts": [{"base": x, "donor": y, "effects": {"Z": 1}}],
    }


def test_display_keeps_source_evidence_and_binds_every_numerical_request():
    task = Task.model_validate(case())
    rows = _events()
    original = {"public": "old", "semantics": content_hash(task.model_dump())}
    internal, data, labels = positions.number(task, rows)
    tag = content_hash(list(positions.encode(internal, data, 0)))
    row = {
        "formal": internal.model_dump(),
        "public": tag,
        "selection": "fit",
        "details": {
            "duplicate_index": 0,
            "training": content_hash(data),
            "original_public": "old",
            "public_names": labels,
        },
        "equations": {"outputs": ["y1 (channel000001) = q1 + xchannel000002"]},
        "scales": {"channel000001": 0.1},
        "measured_starts": ["channel000001"],
        "domains": {},
        "probes": [],
        "review": {},
        "initial_model": {},
        "graph": {"required": [[["channel000002", "channel000001", "path"]]]},
        "stats": {},
        "curves": {"final": [{"channel000001": [1, 2]}]},
    }
    view = public_view.present(row, original)
    assert view["details"] == original
    assert view["formal"] == task.model_dump()
    assert view["equations"]["outputs"] == ["y1 (y) = q1 + xchannel000002"]
    assert view["graph"]["required"] == [[["u", "y", "path"]]]
    assert view["curves"]["final"] == [{"y": [1, 2]}]
    bound, schedules = public_view.recheck(row, view, rows)
    assert bound["names"] == labels
    assert schedules[0]["inputs"].keys() == {"channel000002"}
    assert public_view.present(view, original) == view
    with pytest.raises(ValueError, match="Different public"):
        public_view.present(row, original | {"public": "mismatch"})
    with pytest.raises(ValueError, match="schedules"):
        public_view.recheck(row | {"public": "changed"}, view, rows)
