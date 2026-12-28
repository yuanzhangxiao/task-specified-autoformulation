"""Only the extra sensors may change between two public views of one experiment."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.fitting.public_fitting import content_sha256
from scripts.model_discovery import channels, inputs
from tests.test_model_discovery_inputs import fresh


def additional(packet, request, *, actor="y2", changes=None):
    prompt = (packet / "proposer_prompt.txt").read_text()
    spec = json.loads(request.read_text())["reading"]
    spec["L2"]["claims"][0].update(kind="route_via", actor=actor)
    task, law, split = [
        read_seal(packet / f"{name}.json") for name in ("task", "observation", "train")
    ]
    task["channels"].append(task["channels"][0] | {"name": "stretch"})
    law["target_sd"]["stretch"] = 0.0
    for i, r in enumerate(split["rows"]):
        r["targets"]["stretch"] = [float(i + x) for x in r["external_inputs"]["drive"]]
    split["rows"].reverse()
    if changes:
        changes(task, law, split)
    split["fingerprint"] = content_sha256(split["rows"])
    path = packet.parent / ("packet_" + content_sha256([prompt, task, law, split])[:16])
    path.mkdir()
    (path / "proposer_prompt.txt").write_text(prompt)
    for k, m in (("train", split), ("task", task), ("observation", law)):
        seal(path / (k + ".json"), m)
    return path, spec


def test_link_requires_explicit_measured_participant(tmp_path):
    p, req, _ = fresh(tmp_path)
    t = inputs.load(p, req).data
    richer, extra = additional(p, req)
    old = deepcopy(extra)
    old["L2"]["claims"][0]["actor"] = "internal"
    view = channels.load(t, old, richer, extra)
    assert view.events.lengths == (201,) * 3 and len(set(view.events.groups)) == 3
    assert view.observations["stretch"][::201].tolist() == [0, 1, 2]
    assert view.reference["y1"][::201].tolist() == [0, 0.1, 0.2]
    assert view.matches["stretch"][0]["citation"] == "L2"
    assert not channels.load(t, old, richer, old).matches["stretch"]
    extra["L2"]["claims"][0]["kind"] = "gain_via"
    assert not channels.load(t, old, richer, extra).matches["stretch"]
    rows = deepcopy(t.rows)
    for i, r in enumerate(rows):
        r["targets"]["stretch"] = [float(i)] * len(r["time"])
    for name, mutate in [
        ("forcing", lambda r: r["inputs"]["drive"].__setitem__(42, 2.0)),
        ("forcing", lambda r: r["time"].__setitem__(42, 8.0)),
        ("Shared", lambda r: r["targets"]["position"].__setitem__(42, 2.0)),
        ("events", lambda r: r.update(trajectory_id=rows[1]["trajectory_id"])),
        ("finite", lambda r: r["targets"]["stretch"].__setitem__(0, np.nan)),
    ]:
        changed = deepcopy(rows)
        mutate(changed[0])
        with pytest.raises(ValueError, match=name):
            channels.channels(t, view.brief, changed)


def test_incompatible_law_and_channels(tmp_path):
    p, req, _ = fresh(tmp_path)
    t = inputs.load(p, req).data
    old = json.loads(req.read_text())["reading"]
    for pattern, edit in [
        ("contract", lambda a, b, c: a["channels"][0].update(unit="new")),
        (
            "clean",
            lambda a, b, c: b.update(post_start_errors="independent_centered_gaussian"),
        ),
        ("clean", lambda a, b, c: c.update(name="other")),
        ("contract", lambda a, b, c: a["channels"][-1].update(role="auxiliaries")),
    ]:
        rich, extra = additional(p, req, changes=edit)
        with pytest.raises(ValueError, match=pattern):
            channels.load(t, old, rich, extra)
