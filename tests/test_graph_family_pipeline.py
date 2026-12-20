"""Choosing an equation family is independent of any future forecast request."""

from __future__ import annotations

import pytest

from scripts.graph_family import pipeline


def test_optional_comparison(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(pipeline.release, "packet", lambda _p: ("public", [1, 2, 3]))

    def fit(root, packet, mode, workers):
        seen.append(mode)
        return "fit", "curve", None

    monkeypatch.setattr(pipeline, "_fit", fit)
    monkeypatch.setattr(
        pipeline.choice,
        "decide",
        lambda _, d, f, v: {"artifact_sha256": str(v is not None)},
    )
    public = tmp_path / "public"
    assert pipeline.fit(tmp_path / "a", public, 1, False)["decision"] == "False"
    assert seen == ["all"]
    assert pipeline.fit(tmp_path / "b", public, 1, True)["decision"] == "True"
    assert seen == ["all", "all", "omissions"]
    with pytest.raises(ValueError):
        pipeline.fit(tmp_path / "a", public, 1, True)


def test_all_requests_use_same_model_and_only_inputs(tmp_path, monkeypatch):
    file = tmp_path / "decision.json"
    policy = "fixed_budget"
    pipeline.sealed_write(
        file,
        {"choices": {policy: {"selected": "x"}}, "models": {policy: {"x": {"k": 1}}}},
    )
    monkeypatch.setattr(
        pipeline.prefix, "calculate", lambda md, q: {"y": md["k"] * q["u"]}
    )
    req = [{"u": 1}, {"u": 2}]
    result = pipeline.issue(tmp_path / "predict", file, req, policy, 1)
    assert result["predictions"] == [{"y": 1}, {"y": 2}]
    assert result == pipeline.issue(tmp_path / "predict", file, req, policy, 1)
    with pytest.raises(ValueError):
        pipeline.issue(tmp_path / "predict", file, req[::-1], policy, 1)
