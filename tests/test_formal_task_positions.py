"""Spelling cannot allocate numerical coordinates or perturbation slots."""

from copy import deepcopy

import pytest

from autoformalism.research.formal_task import Task
from scripts.formal_tasks import example, neutral, positions, prepare
from tests.test_formal_task import case
from tests.test_graph_release_contrasts import _events


def test_hiding_channels_is_invariant_to_generated_name_collisions():
    src = Task.model_validate(case())
    data = _events()
    original = deepcopy(data)
    numbered, rows, labels = positions.number(src, data)
    packet = positions.encode(numbered, rows, 0)
    assert positions.stress(src, data, packet, 0) == 2
    for y, u in [
        ("autoM0", "p01"),
        ("measured", "required"),
        ("channel000002", "channel000001"),
        ("B", "A"),
        ("A", "B"),
    ]:
        other = neutral.substitute(src, data, {"y": y, "u": u})
        task, samples, names = positions.number(*other)
        assert positions.encode(task, samples, 0) == packet
        assert neutral.substitute(task, samples, names) == other
    assert data == original
    assert neutral.substitute(numbered, rows, labels) == (src, data)
    assert positions.encode(numbered, rows, 1) != packet
    with pytest.raises(ValueError, match="duplicate index"):
        positions.encode(numbered, rows, -1)
    with pytest.raises(ValueError, match="spelling"):
        positions.stress(src, data, packet, 1)


def test_different_roles_and_events_remain_different():
    task = Task.model_validate(case())
    data = _events()
    t, rows, _ = positions.number(task, data)
    altered = deepcopy(rows)
    first = next(iter(altered[0]["targets"]))
    altered[0]["targets"][first][1] += 1
    assert positions.encode(t, altered, 0) != positions.encode(t, rows, 0)
    diff, _, _ = positions.number(Task.model_validate(case("path")), data)
    assert positions.encode(diff, rows, 0) != positions.encode(t, rows, 0)


def test_registration_still_uses_public_symbols_and_detects_tampering(tmp_path):
    src = tmp_path / "example"
    out = tmp_path / "study"
    example.write(src)
    args = src / "inputs", src / "example.json"
    receipt = positions.build(out, *args)
    assert receipt == positions.build(out, *args)
    first = receipt["tasks"]["voltage"]
    assert first["public_names"] == {"channel000001": "y", "channel000002": "u"}
    assert receipt["invariance_checks"] == 2
    assert "voltage" not in (out / "compiled/voltage/proposer_prompt.txt").read_text()
    orig, register = positions.original(out)
    expected = prepare.prepare(tmp_path / "unmodified", *args)
    assert register == expected
    assert positions.original(out / "register") == (orig, register)
    (orig / "voltage/proposer_prompt.txt").write_text("changed")
    with pytest.raises(ValueError, match="Changed declaration"):
        positions.original(out)
