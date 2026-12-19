"""Cross-fitting and scoring safeguards, including the case of no usable signal."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.forecast_all import (
    audit,
    batch,
    controls,
    effort,
    fit,
    inspection,
    prepare,
    recover,
    report,
    score,
)
from scripts.graph_release import example


def test_future_changes_leave_request_equal():
    r = example._train(2)
    ids = [r["trajectory_id"]]
    original = batch.requests([r], ids)
    changed = deepcopy(r)
    changed["targets"]["level"][1:] = [999] * 16
    assert batch.requests([changed], ids) == original
    changed["targets"]["level"][0] = 9.0
    assert batch.requests([changed], ids) != original
    with pytest.raises(ValueError, match="Missing"):
        batch.requests([], ids)


def test_metrics_retain_undefined_and_failed():
    r = example._train(1)
    shot = {
        "status": "forecast",
        "warnings": [],
        "predicted": {"level": [1000] + [2.0] * 16},
    }
    info = score.error(r, shot, {"level": 2.0})
    # Large time-zero errors do not enter a post-initial score.
    assert info["nmse"] == pytest.approx(
        np.mean((np.array(r["targets"]["level"][1:]) - 2) ** 2) / 4
    )
    bad = score.error(r, shot, {"level": 0})
    assert bad["nmse"] is None and bad["rmse"]["level"] > 0
    failed = score.error(r, {"status": "failed", "reason": "blowup"}, {"level": 2.0})
    assert failed["status"] == "failed" and failed["nmse"] is None
    data = [
        {"nmse": {"x": 0.1, "y": 0.2}},
        {"nmse": {"x": None}},
        {"nmse": {"y": 10.0}},
    ]
    d = score.describe(data, "x")
    assert d["attempted"] == 2 and d["missing"] == 2 and d["scored"] == 1
    assert score.paired(data, "x", "y")["worse"] == 1


def test_equal_training_worlds_and_unavoidable_error():
    for scale in (1.0, 0.1):
        kw = {"scale": scale, "tied": True, "gaussian": True}
        text, a = controls.generate(**kw, world="u")
        other, b = controls.generate(**kw, world="v")
        assert text == other
        for first, second in zip(a, b, strict=True):
            np.testing.assert_allclose(
                first["targets"]["y"], second["targets"]["y"], rtol=0, atol=1e-14
            )
        e = controls.design(1.0, -1.0, scale)
        m = controls.bound(e, scale, [2.0] * len(e["time"]))
        assert m["mse_v"] == pytest.approx(m["mse_u"])
        assert m["mse_v"] == pytest.approx(m["minimax_if_tied"])
        assert m["minimax_if_tied"] > 0


def test_replay_ranking_uses_only_fitting_terminal(monkeypatch):
    rows = [example._train(i) for i in range(2)]

    def replay(m, train):
        assert train == rows
        return m["score"]

    monkeypatch.setattr(recover.graph, "assess", replay)
    a = {"parameters": {"k": 0.0}, "score": {"nmse": 1.0, "warnings": [], "steps": 2}}
    b = {
        "parameters": {"k": 10.0},
        "score": {"nmse": 0.1, "warnings": ["negative"], "steps": 4},
    }
    records = []
    result = recover._score([("a", a), ("b", b), ("dup", b)], rows, records)
    assert result["terminal"] == "a" and len(records) == 2
    assert recover._score([("b", b)], rows, [])["terminal"] == "b"


def test_tiny_panel_retains_refusals_and_rejects_tampering(tmp_path):
    toy = tmp_path / "source"
    example.make(toy)
    paths = [toy / "forbidden"]
    b, n, p, out = [tmp_path / k for k in ("base", "numbers", "curves", "scores")]
    roster = prepare.prepare(b, paths)
    assert prepare.check(b, paths) == roster and len(roster["records"]) == 5
    numbers = fit.panel(n, b, paths)
    assert numbers == fit.verify(n, b, paths)
    sealed = batch.run(p, b, n, paths)
    assert sealed["requested"] == 6
    order = tmp_path / "order"
    locked = inspection.lock(order, p, b, n, paths)
    assert inspection.lock(order, p, b, n, paths) == locked
    results = score.evaluate(out, p, b, n, paths)
    audit_gap = inspection.audit(order, p, out, paths)
    assert audit_gap["summary"] == {"comparable": 0}
    assert audit_gap["status"] == {"no_graph": 6}
    assert score.evaluate(out, p, b, n, paths) == results
    assert results["methods"] == {"response_reference": 6}
    assert results["science_verified"] == 5
    assert results["groups"]["all"]["registered"]["attempted"] == 0
    assert results["groups"]["all"]["primary"]["scored"] == 6
    a, t, html = (tmp_path / k for k in ("proof", "timing", "review"))
    proof = audit.run(a, out, p, paths)
    assert proof["verified"] == {"response_reference": 6, "persistence": 6}
    assert proof["old_parent_matches"] is None and proof["events"] == 6
    cost = effort.run(t, p, b, n, paths)
    assert cost == effort.run(t, p, b, n, paths)
    assert cost["all_arms"]["count"] == 6
    detail = report.collect(out, p, b, n, paths, a, t, None, inspection=order)
    assert detail["inspection"] == audit_gap
    assert len(detail["events"]) == 6 and detail["audit"] == proof
    receipt = report.render(html, detail)
    assert report.render(html, detail) == receipt
    assert "equations.json" in receipt["files"]
    rows = (html / "trajectories.jsonl").read_text().splitlines()
    assert [json.loads(r) for r in rows] == detail["events"]
    assert (html / "forecast-review.zip").is_file()
    (html / "events.csv").write_text("unverified")
    with pytest.raises(ValueError, match="new location"):
        report.render(html, detail)
    (p / "forbidden/fold-0/predictions.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        audit.run(a, out, p, paths)
    with pytest.raises(ValueError, match="digest"):
        score.evaluate(out, p, b, n, paths)
