"""Check role-only routing, omissions and immutable training provenance."""

import json
from zipfile import ZipFile

import numpy as np
import pytest

from autoformalism.research.formal_task import Task
from autoformalism.staged_topology import content_hash
from scripts.pathway_assessment import public, reconstruction
from tests.test_formal_task import COMMON


def fixture(measured=True):
    channels = [
        {"name": x, "role": "targets", "unit": ""}
        for x in (["a", "b", "d"] if measured else ["a", "b"])
    ] + [{"name": "k", "role": "auxiliaries", "unit": ""}]
    task = Task.model_validate(
        COMMON
        | {
            "initialization": "shared_causal_initialization",
            "channels": channels,
            "mechanisms": [
                {
                    "kind": "delayed_removal",
                    "source": "a",
                    "stock": "b",
                    "baseline": "k",
                    "measured_rate": "d" if measured else None,
                }
            ],
        }
    )
    rows = []
    for i in range(4):
        targets = {"a": [1, 2, 3 + i, 4], "b": [1 + i, 2, 6, 7]}
        if measured:
            targets["d"] = [2, 2, 3, 5 + i]
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": [0, 1, 2, 3],
                "targets": targets,
                "inputs": {},
                "auxiliaries": {"k": [1] * 4},
                "covariates": {},
            }
        )
    return public.PublicCase(task, rows, {}, {})


def test_only_measurements_route_to_reconstruction(tmp_path):
    c = fixture()
    m = c.task.mechanisms[0]
    panel = c.panel(m)
    assert set(panel.signals) == {"a", "b", "k"}
    np.testing.assert_array_equal(panel.response[0], [1, 1, 2, 4])
    result = reconstruction.experiment(c, m, tmp_path, "item", "pin")
    assert len(result["events"]) == 4
    assert result == reconstruction.experiment(c, m, tmp_path, "item", "pin")
    h = fixture(False)
    m = h.task.mechanisms[0]
    assert reconstruction.experiment(h, m, tmp_path, "h", "pin")["status"] == (
        "loss_unobserved"
    )
    with pytest.raises(ValueError):
        h.panel(m)
    c.rows[0]["time"][-1] = 6
    with pytest.raises(ValueError, match="clock"):
        c.panel(c.task.mechanisms[0])


def test_changed_data_and_unsafe_names_rejected(monkeypatch, tmp_path):
    c = fixture()
    with ZipFile(tmp_path / "receipt.zip", "w") as archive:
        doc = "a" * 64
        item = {
            "training": content_hash(c.rows),
            "document": doc,
            "binding": {
                "formal": c.task.model_dump(mode="json"),
                "public": "b",
                "names": {},
                "selection": content_hash({"graph": {}}),
            },
        }
        archive.writestr(
            "b/selection.json",
            json.dumps({"graph": {}, "artifact_sha256": item["binding"]["selection"]}),
        )
        monkeypatch.setattr(
            public.release, "packet", lambda _: (c.task.encode(doc), c.rows)
        )
        assert public.read_case(tmp_path, "p", item, archive).task == c.task
        with pytest.raises(ValueError, match="identifier"):
            public.read_case(tmp_path, "../p", item, archive)
        c.rows[1]["targets"]["d"][-1] += 1
        with pytest.raises(ValueError, match="Changed"):
            public.read_case(tmp_path, "p", item, archive)
        c.rows[0]["trajectory_id"] = "validation_event"
        with pytest.raises(ValueError, match="training"):
            public.read_case(tmp_path, "p", item, archive)
