"""A warning or missing baseline should not change the proposed parent roster."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import breadth_panel as panel


def _stub():
    data = {
        "events": ["train_a"],
        "omitted": ["train_b"],
        "fold_sha256": content_hash([1]),
    }
    return {
        "pool": [dict.fromkeys(panel.search.audit.KEYS, x) for x in "abc"],
        "previous": ["a", "b"],
        "train": [1],
        "data": data,
        "blockers": {},
    }


def test_reject_lost_original_or_duplicate_or_changed_data():
    p = _stub()
    panel.check_pool(p, p["data"], p["previous"])
    panel.check_pool(p | {"blockers": {"u": "absent"}}, p["data"], None)
    dup = deepcopy(p)
    dup["pool"][2]["structure"] = "a"
    for bad, old in (
        (dup, ["a", "b"]),
        (p, ["a", "c"]),
        (p, None),
        (p | {"train": [2]}, ["a", "b"]),
    ):
        with pytest.raises(ValueError, match="registered"):
            panel.check_pool(bad, p["data"], old)


def test_unbound_rows_cannot_reach_constructor(tmp_path, monkeypatch):
    prior = {"choices": {"x/full": "different"}}
    p = tmp_path / "x/full"
    sealed_write(p / "choice.json", {})
    sealed_write(p / "coverage.json", {"input": {}})
    monkeypatch.setattr(
        panel.locks, "_input", lambda *_: pytest.fail("opened observations")
    )
    with pytest.raises(ValueError, match="Unbound"):
        panel.subset(tmp_path, "x/full", prior)


def test_blocked_labels_and_all_widths_survive_resume(tmp_path, monkeypatch):
    p = _stub() | {"blockers": {"u": "absent"}}
    plan = sealed_write(tmp_path / "plan.json", {"source": {}, "policy": panel.POLICY})
    pin = plan["artifact_sha256"]
    monkeypatch.setattr(panel, "subset", lambda *_: ("", p["train"], p["data"]))
    monkeypatch.setattr(panel.search.pools, "prepare_subset", lambda *_: p)
    monkeypatch.setattr(panel.search.pools, "_archived", lambda *_: None)
    for row in p["pool"]:
        row.update(variants=[], screen="insufficient_input_evidence")
    label = "x/full"

    def run():
        return panel.fit(tmp_path, tmp_path, label, pin)

    first = run()
    assert set(first["arms"]) == {"2", "6", "12", "24"}
    assert all(not a["calls"] and not a["winner"] for a in first["arms"].values())
    assert first["arms"]["24"]["shortfall"] == 21
    monkeypatch.setattr(
        panel.search.pools, "prepare_subset", lambda *_: pytest.fail("reran")
    )
    assert first == run() == sealed_read(tmp_path / label / "summary.json")
    with pytest.raises(ValueError, match="Wrong panel"):
        panel.fit(tmp_path, tmp_path, label, "different")
