"""Budget review uses the model available at the time of each revision."""

from __future__ import annotations

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.graph_family import prefix, search
from scripts.orion_cycles.search import initial


def test_blind_order_limits_and_same_prefix(tmp_path):
    point = initial(False, 1, None).tolist()
    base = search.export(
        {"input": "u", "target": "y", "orientation": [1, 1], "scales": {}}, point, []
    )
    selected = {"parent": base}
    for arm in search.ARMS:
        root = tmp_path / arm
        next_p = [*point, 0.05]
        terms = ["activation/xv"]
        fit = sealed_write(
            root / "round-01-1.json",
            {"value": {"audit": {}, "terms": terms, "point": next_p}},
        )
        sealed_write(
            root / "choice.json",
            {
                "choice": {
                    "records": [
                        {"after": "initial", "scores": {}},
                        {"after": "round-01-1", "scores": {"round-01-1": {}}},
                    ]
                },
                "history": {"round-01-1.json": fit["artifact_sha256"]},
            },
        )
        selected[arm] = search.export(base, next_p, terms)
    candidates = prefix.proposals(tmp_path, selected, None)
    assert set(candidates) == set(prefix.order())
    assert candidates["broad-1"] == base
    assert candidates["broad-2"] == candidates["broad-6"] == selected["broad"]
    with pytest.raises(ValueError, match="Incorrect final"):
        prefix.proposals(tmp_path, selected | {"staged": base}, None)


def test_request_identity_can_only_reuse_same_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(
        prefix, "calculate", lambda model, req: {"predicted": req["values"]}
    )
    args = tmp_path, "tag", {}, {"sample": {"values": [1.0]}}
    a = prefix.batch(*args)
    assert prefix.batch(*args) == a
    with pytest.raises(ValueError):
        prefix.batch(*args[:3], {"sample": {"values": [2.0]}})
