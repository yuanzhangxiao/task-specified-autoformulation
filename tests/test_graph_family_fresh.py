"""Every policy forecasts the same synthetic requests before external scoring."""

from __future__ import annotations

import pytest

from autoformalism.staged_topology import content_hash
from scripts.graph_family import fresh


def test_new_schedules_require_each_forecast(tmp_path, monkeypatch):
    graph = {"index": 1}
    tag = content_hash(graph)
    req = {"0": {"control": 0}, "1": {"control": 1}}
    spec = {"index": {"model": tag}, "schedules": content_hash(req)}
    monkeypatch.setattr(fresh, "setup", lambda *_: (spec, {tag: graph}, req))
    monkeypatch.setattr(
        fresh.prefix, "calculate", lambda g, v: {"predicted": [float(v["control"])]}
    )
    args = [tmp_path / k for k in ("issued", "packet", "fit", "design")]
    receipt = fresh.issue(*args, 1)
    assert fresh.locked(*args)[1] == receipt
    assert fresh.issue(*args, 1) == receipt
    req["0"]["control"] = 3
    with pytest.raises(ValueError, match="Changed"):
        fresh.locked(*args)
