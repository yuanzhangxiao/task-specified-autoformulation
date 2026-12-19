"""Designed negative and positive controls for intervention and mediation."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_release import (
    basis,
    flow,
    flow_terms,
    guard,
    guard_probes,
    guard_replay,
    language,
    pipeline,
    release,
)
from scripts.graph_release.flow_terms import Atom
from tests.test_graph_release_construct import PROMPT, records
from tests.test_graph_release_guard import _seal
from tests.test_orion_fitting import _custom


def _term(signal, gain, mode="identity"):
    return {
        "atom": Atom("linear", (signal,), mode).key(),
        "gain": gain,
        "seed": [] if mode == "identity" else [2.0],
    }


def _continuous(rows, prompt, terms, rule):
    """Synthetic export with explicit gains to isolate the checking path."""
    c = language.interpret(prompt, rows)
    info = flow_terms.geometry(c, rows, basis.settings(rows, c))
    model = {
        "contract": c,
        "settings": info,
        "rule": rule,
        "equations": [{"output": y, "terms": terms[y]} for y in c["targets"]],
        "graph_review": {"admissible": True},
    }
    common = {
        "engine": "continuous",
        "public": content_hash([prompt, rows]),
        "route": "original",
        "reason": "synthetic",
    }
    choice = _seal(
        common
        | {
            "semantics": content_hash(flow.implementation()),
            "model": model,
            "alternatives": [],
        }
    )
    return _seal(
        common
        | {
            "protocol": pipeline.VERSION,
            "training_only": True,
            "semantics": content_hash(pipeline.implementation()),
            "choice": choice,
        }
    )


@pytest.mark.parametrize("rule", ["left", "linear"])
def test_direct_effect_cannot_hide_canceled_mediation(rule):
    rows = records()
    for row in rows:
        row["targets"] = {y: [0.0] * len(row["time"]) for y in ("a", "b", "y")}
    p = (
        "Predict a, b, y. Use measured initial values. "
        "a must influence y. b must influence y. "
        "u must influence y through a hidden state."
    )
    # Two filters with distinct internal names, identical dynamics and opposite
    # readout gains. The direct input term is active throughout.
    terms = {
        "a": [_term("u", 1.0, "serial")],
        "b": [_term("u", 1.0, "serial")],
        "y": [_term("a", 1.0), _term("b", -1.0), _term("u", 1.0)],
    }
    item = _continuous(rows, p, terms, rule)
    e = inputs(rows[0])
    changed = e | {"inputs": e["inputs"] | {"u": [0.0] * len(e["time"])}}
    a, b = guard.predict(item, [e, changed])
    assert abs(a["y"][-1] - b["y"][-1]) > 0.1
    g = guard.review(item, p, rows)
    assert g["verdict"] == "abstain"
    assert "response_unverified" in g["reasons"]
    assert all(t["passed"] for t in g["alternatives"][0]["claims"][:2])
    # Let one filter dominate. The same path now has a measurable effect.
    good = deepcopy(item["choice"]["model"])
    good["equations"][-1]["terms"][1]["gain"] = -0.5
    item["choice"]["alternatives"] = [item["choice"]["model"]]
    item["choice"]["model"] = good
    _seal(item["choice"])
    _seal(item)
    g = guard.review(item, p, rows)
    assert g["verdict"] == "abstain"
    assert [a["verdict"] for a in g["alternatives"]] == ["pass", "abstain"]
    hit = g["alternatives"][0]["claims"][-1]["any_of"][0]
    assert hit["status"] == "witnessed"
    assert hit["net"]["normalized_change"] != hit["mediated"]["normalized_change"]
    assert guard.predict(item, [e], alternative=1) == [a]


def test_self_lag_is_not_a_hidden_input_path():
    rows = records()
    p = PROMPT + " u must affect y through a hidden state."
    terms = {"y": [_term("u", 1.0), _term("y", -0.3, "lag")]}
    item = _continuous(rows, p, terms, "linear")
    assert guard.review(item, p, rows)["reasons"] == ["hidden_missing"]


def test_no_initial_only_or_constant_source_witness():
    rows = records()
    for r in rows:
        r["inputs"]["u"] = [1.0] * len(r["time"])
    p = PROMPT + " u must affect y."
    item = _continuous(rows, p, {"y": [_term("u", 1.0)]}, "left")
    assert guard.review(item, p, rows)["reasons"] == ["no_source_variation"]
    for i, r in enumerate(rows):
        r["time"] = [0.0, 1.0]
        r["inputs"] = {"u": [float(i), 0.0]}
        r["targets"] = {"y": [1.0, 1.0]}
    item = _continuous(rows, p, {"y": [_term("u", 1.0)]}, "left")
    assert guard.review(item, p, rows)["reasons"] == ["response_unverified"]


def test_fixed_covariate_intervention_and_replay_integrity(tmp_path):
    rows = records()
    p = PROMPT + " level must affect y through memory."
    for i, r in enumerate(rows):
        r["covariates"] = {"level": float(i)}
        r["targets"]["y"] = (2.0 + i * np.array(r["time"])).tolist()
    item = pipeline.fit(tmp_path, p, rows)
    assert item["engine"] == "portable"
    assert guard.review(item, p, rows)["verdict"] == "pass"
    changed = deepcopy(item)
    changed["choice"]["model"]["equations"][0]["gains"] = [0.0]
    _seal(changed)
    assert guard.review(changed, p, rows)["verdict"] == "abstain"
    with pytest.raises(ValueError, match="choice_binding_failed"):
        guard.predict(changed, [inputs(rows[0])])


def test_unresolved_mesh_difference_cannot_satisfy_required_response(monkeypatch):
    rows = records()
    p = PROMPT + " u must affect y."
    item = _continuous(rows, p, {"y": [_term("u", 1.0)]}, "linear")
    frozen = guard_probes._flow

    def disagree(model, event, question, value, factor):
        states = frozen(model, event, question, value, factor)
        if factor == 2:
            states[1] += 2.0
        return states

    monkeypatch.setattr(guard_probes, "_flow", disagree)
    assert guard.review(item, p, rows)["reasons"] == ["response_unverified"]


@pytest.mark.parametrize(
    ("domain", "bad"),
    [
        ("positive", 0.0),
        ("nonnegative", -1e-18),
        ("unrestricted", float("inf")),
        ("unspecified", float("nan")),
    ],
)
def test_no_tolerance_or_nonfinite_pass(domain, bad):
    with pytest.raises(ValueError):
        guard_replay.validate([1.0, bad], domain)


def test_legacy_protected_scope(tmp_path, monkeypatch):
    rows, constructor = _custom(monkeypatch)
    monkeypatch.setattr(
        release.pool, "generate", lambda c, rows, limit: constructor(c, rows, 1)
    )
    out = pipeline.fit(tmp_path, "public", rows)
    assert out["engine"] == "protected"
    g = guard.review(out, "public", rows)
    assert g["scope"] == "legacy_graph_receipt_and_finite_grid_only"
    assert g["verdict"] == "pass"
    assert guard.predict(out, [inputs(rows[0])]) == pipeline.predict(
        out, [inputs(rows[0])]
    )
