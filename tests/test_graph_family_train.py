"""Check assignment invariance, access to exact subsets and changed seals."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from scripts.graph_family import train


def samples():
    t = np.linspace(0, 9, 30)
    return [
        {
            "trajectory_id": f"train_{i:03d}",
            "time": t.tolist(),
            "auxiliaries": {},
            "covariates": {},
            "inputs": {"w": (i * t).tolist()},
            "targets": {"s": (t - i).tolist()},
        }
        for i in range(8)
    ]


def test_primary_fit_includes_all_events_and_assignments_never_use_outcomes():
    rows = samples()
    changed = deepcopy(rows)
    changed[1]["targets"]["s"] = [0.0] * 30
    assert train.configuration("", rows, "all")["assign"] == {"full": []}
    for mode in ["omissions", "singles"]:
        conf = train.configuration("", rows, mode)
        assert conf["assign"] == train.configuration("", changed, mode)["assign"]
        for omit in conf["assign"].values():
            assert not set(omit) & {
                e["trajectory_id"] for e in train.subset(rows, omit)
            }
    with pytest.raises(ValueError):
        train.configuration("", rows + rows, "all")


def test_wrong_cache_or_assignment_cannot_launch(tmp_path, monkeypatch):
    packet = tmp_path / "public"
    packet.mkdir()
    cache = tmp_path / "earlier"
    monkeypatch.setattr(train.release, "packet", lambda _: ("prompt", samples()))
    with pytest.raises(ValueError, match="checkpoint"):
        train.fit(tmp_path / "out", packet, "all", 1, {"fold-0": cache})
    with pytest.raises(ValueError, match="separate"):
        train.fit(packet / "x", packet, "all", 1, {})
    monkeypatch.setattr(train.cold, "scope", lambda *a: ({"mode": "whole"}, {}))
    monkeypatch.setattr(train.cold.design, "evidence", lambda _: "whole")
    with pytest.raises(FileNotFoundError):
        train.prepare(tmp_path / "result", "text", samples(), cache)


def test_unsupported_contract_does_not_use_cache(tmp_path):
    with pytest.raises(ValueError):
        train.prepare(
            tmp_path / "o", "A generic conditional", samples(), tmp_path / "x"
        )
