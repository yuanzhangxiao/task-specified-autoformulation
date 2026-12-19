"""Only invented training data and input-only schedules enter these controls."""

import json
from copy import deepcopy

import numpy as np
import pytest
from scipy.linalg import expm

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_release import guard, pipeline, release
from tests.test_graph_release_construct import PROMPT, records
from tests.test_orion_signed import _signed


def _seal(item):
    item["artifact_sha256"] = content_hash(
        {k: v for k, v in item.items() if k != "artifact_sha256"}
    )
    return item


def _pair(scaled=False):
    """Two measured states with an exact left-held input and no hidden state."""
    rows = []
    t = np.linspace(0, 1, 33)
    f = expm(np.array([[-2.9, 0.0, 1.0], [1.0, -3.1, 0.0], [0.0, 0.0, 0.0]]) / 32)
    for i in range(6):
        u = np.sin((i + 2) * t) + 1.7 * scaled + 0.5 * (t >= 0.25) - 0.8 * (t >= 0.625)
        xy = [[0.2 + 0.04 * i, 0.3 - 0.03 * i]]
        for u0 in u[:-1]:
            xy.append((f @ np.r_[xy[-1], u0])[:2])
        a, b = np.asarray(xy).T
        rows.append(
            {
                "trajectory_id": f"train_{i:03}",
                "time": t.tolist(),
                "inputs": {"u": u.tolist()},
                "auxiliaries": {},
                "covariates": {},
                "targets": {
                    "a": a.tolist(),
                    "b": (b * (1e12 if scaled else 1.0)).tolist(),
                },
            }
        )
    return rows


TWO = "Predict a, b. Use observed initial values. u must affect a. a must affect b."


@pytest.mark.parametrize(
    ("role", "expected"), [("a hidden state", "abstain"), ("memory", "pass")]
)
def test_measured_intermediate_is_not_hidden(tmp_path, role, expected):
    rows = _pair()
    p = (
        TWO + f" u must affect b through {role}."
        " Error bound for a = .0001. Error bound for b = .0001."
    )
    out = pipeline.fit(tmp_path, p, rows)
    assert out["engine"] == "continuous" and out["route"] == "original"
    g = guard.review(out, p, rows)
    assert g["verdict"] == expected
    claims = g["alternatives"][0]["claims"]
    assert claims[1]["passed"]  # A measured source is intervened on after its start.
    if expected == "abstain":
        assert "hidden_missing" in g["reasons"]
    else:
        assert claims[2]["any_of"][0]["mediated"]["sample"] > 0


def test_across_equation_cancellation_and_hidden_route(tmp_path):
    rows = records()
    for row in rows:
        u, v = map(np.array, row["inputs"].values())
        row["targets"] = {"a": (1 + u + v).tolist(), "b": (2 + v).tolist()}
    p = TWO + " v must affect a. u must affect b."
    out = pipeline.fit(tmp_path / "cancel", p, rows)
    assert out["route"] == "original"
    g = guard.review(out, p, rows)
    assert g["verdict"] == "abstain" and "response_unverified" in g["reasons"]
    assert not g["alternatives"][0]["claims"][-1]["passed"]
    assert g["alternatives"][0]["claims"][1]["passed"]

    p = PROMPT + " u or v must influence y through a hidden state."
    rows = records(pattern="memory")
    out = pipeline.fit(tmp_path / "hidden", p, rows)
    g = guard.review(out, p, rows)
    assert g["verdict"] == "pass"
    for a in g["alternatives"]:
        choices = a["claims"][0]["any_of"]
        assert len(choices) == 2
        assert any(w.get("mediated") and w["net"] for w in choices)


def test_all_alternatives_checked_even_after_failure(tmp_path):
    p = PROMPT + " u or v must affect y."
    rows = records(same=True)
    item = pipeline.fit(tmp_path, p, rows)
    assert item["route"] == "warning"
    g = guard.review(item, p, rows)
    assert len(g["alternatives"]) == 2 and g["verdict"] == "pass"
    assert guard.predict(item, [inputs(rows[0])], alternative=1)
    # Exercise independent checking without relying on a cached review fact.
    choice = item["choice"]
    bad = deepcopy(choice["model"])
    bad["equations"][0]["gains"] = [0.0]
    choice["alternatives"].insert(0, bad)
    _seal(choice)
    _seal(item)
    q = guard.review(item, p, rows)
    assert q["verdict"] == "abstain"
    assert [e["verdict"] for e in q["alternatives"]] == ["pass", "abstain", "pass"]


def test_returned_sign_and_batch_invariance(tmp_path):
    p = (
        TWO + " b must stay nonnegative."
        " Error bound for a = .0001. Error bound for b = 1e8."
    )
    rows = _pair(scaled=True)
    item = pipeline.fit(tmp_path, p, rows)
    assert guard.review(item, p, rows)["verdict"] == "pass"
    e = inputs(rows[0])
    other = e | {"time": (3 * np.array(e["time"])).tolist()}
    assert guard.predict(item, [e, other]) == guard.predict(item, [e]) + guard.predict(
        item, [other]
    )
    assert guard.predict(item, [other, e])[1] == pipeline.predict(item, [e])[0]
    bad = e | {
        "initial": {"a": -1e-10, "b": 0.0},
        "inputs": {"u": [0.0] * len(e["time"])},
    }
    assert min(pipeline.predict(item, [bad])[0]["b"]) < -1
    with pytest.raises(ValueError, match="output_domain_violation"):
        guard.predict(item, [e, bad])
    with pytest.raises(ValueError, match="output_domain_violation"):
        guard.predict(item, [e | {"initial": e["initial"] | {"b": -1.0}}])


def test_positive_interior_crossing(tmp_path):
    rows = records()
    for i, r in enumerate(rows):
        u = np.resize([1.0, -2.0], len(r["time"])) * (i + 1)
        r["inputs"] = {"u": u.tolist()}
        r["targets"] = {"y": (u * u - 0.001).tolist()}
    p = PROMPT + " y must be positive. u must affect y. Error bound for y = .000001."
    out = pipeline.fit(tmp_path, p, rows)
    assert out["route"] == "original"
    assert guard.review(out, p, rows)["verdict"] == "abstain"
    with pytest.raises(ValueError):
        guard.predict(out, [inputs(rows[0])])


def test_legacy_mixed_scope_is_explicit(tmp_path, monkeypatch):
    _, _, rows, generate = _signed(monkeypatch)
    monkeypatch.setattr(release.pool, "generate", generate)
    item = pipeline.fit(tmp_path, "public", rows)
    g = guard.review(item, "public", rows)
    assert g["verdict"] == "pass" and g["scope"].startswith("legacy")
    assert min(guard.predict(item, [inputs(rows[0])])[0]["y"]) < 0


def test_public_binding_input_boundary_and_abstention(tmp_path):
    rows = records()
    p = PROMPT + " u must influence y."
    item = pipeline.fit(tmp_path / "good", p, rows)
    frozen = deepcopy(item)
    g = guard.review(item, p, rows)
    assert g["verdict"] == "pass" and g == guard.review(item, p, rows[::-1])
    assert g["export"] == item["artifact_sha256"]
    json.dumps([g, guard.implementation()], allow_nan=False)
    assert guard.review(item, p + " ", rows)["verdict"] == "abstain"
    assert guard.review(item, p, rows[:-1])["verdict"] == "abstain"
    e = inputs(rows[0])
    for bad in [[], rows, [e | {"targets": {}}], [e | {"initial": {"y": np.nan}}]]:
        with pytest.raises(ValueError):
            guard.predict(item, bad)
    for k in [-1, True, 2, 1.5]:
        with pytest.raises(ValueError):
            guard.predict(item, [e], alternative=k)
    assert item == frozen
    refused = pipeline.fit(tmp_path / "bad", PROMPT + " Unknown clause.", rows)
    for changed in [refused, item | {"route": "warning"}, {}]:
        assert guard.review(changed, p, rows)["verdict"] == "abstain"
        with pytest.raises(ValueError):
            guard.predict(changed, [e])
