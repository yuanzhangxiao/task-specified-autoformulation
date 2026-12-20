"""Exercise the single public binding with no prior model or human mapping."""

from copy import deepcopy

import pytest

from scripts.graph_panel import build, panel


def test_order_depends_on_qualified_models_and_evidence():
    base = {"order": ["response_reference", "persistence"]}
    a = {"status": "graph", "projection": {"contract": {"family": "balance"}}}
    b = {"status": "graph", "projection": {"contract": {"family": "feedback"}}}
    c = {"status": "unsupported", "projection": {"contract": None}}
    assert build.choose(base, a, {}, None)[0] == "balance"
    assert build.choose(base, c, {}, None) == base["order"]
    assert build.choose(base, b, {}, None)[0] == "feedback"
    assert build.choose(base, b, {"model": {"valid": True}}, None)[:2] == [
        "oscillator",
        "feedback",
    ]
    original = {"order": ["original", *base["order"]]}
    assert build.choose(original, a, {}, None) == original["order"]
    assert build.choose(original, a, {}, {"choice": "k"})[:2] == [
        "protected_response",
        "original",
    ]
    with pytest.raises(ValueError):
        build.choose(base, a, {"model": {"valid": True}}, None)


def test_fresh_fit_and_checkpoint(tmp_path):
    pytest.importorskip("casadi")
    from tests.test_automatic_graphs_balance import data

    text, train = data()
    learned = build.train(tmp_path, text, train[:-1])
    assert build.restore(tmp_path)["decision"] == learned
    assert learned["order"][0] == "balance"
    assert learned["new_hypotheses"] == "unresolved"
    assert learned == build.train(tmp_path, text, list(reversed(train[:-1])))
    changed = deepcopy(train[:-1])
    changed[-1]["targets"]["level"][-1] += 0.1
    with pytest.raises(ValueError):
        build.train(tmp_path, text, changed)


def test_separate_roots_and_sources(tmp_path):
    root = tmp_path / "fits"
    for paths in [
        [],
        [root / "packet"],
        [tmp_path],
        [tmp_path / "a" / "pub", tmp_path / "b" / "pub"],
    ]:
        with pytest.raises(ValueError):
            panel.valid(root, paths)
