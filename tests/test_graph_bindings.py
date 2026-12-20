"""A shared graph for all supported readings. No selection on request outcomes."""

from copy import deepcopy

import pytest

from autoformalism.staged_topology import content_hash
from scripts.graph_choice import __main__ as cli
from scripts.graph_choice import bindings as b


def context():
    scope = {"basis": "channel_roles_only", "domains": {"a": "nonnegative"}}
    base = {
        "decision": {
            "order": ["response_reference", "persistence"],
            "scientific_report": "earlier unresolved",
        },
        "ctx": {"fit": {"channel_scope": scope}},
    }
    candidate = {"choices": {}, "contract": {"status": "unsupported_specification"}}
    choice = {
        "name": None,
        "public": content_hash(["prompt", []]),
        "artifact_sha256": "before",
    }
    return base, candidate, choice


def test_cli_detects_existing_experiment(tmp_path):
    (tmp_path / b.FOLDER).mkdir()
    assert cli.strategy(tmp_path) is b
    (tmp_path / b.commands.FOLDER).mkdir()
    with pytest.raises(ValueError, match="Conflicting"):
        cli.strategy(tmp_path)


def test_must_keep_an_existing_hypothesis_or_a_negative_verdict(tmp_path, monkeypatch):
    monkeypatch.setattr(b.prepare, "source", lambda *_: pytest.fail("Should skip"))
    for key in ("name", "result", "order", "scope"):
        init = context()
        if key == "name":
            init[-1]["name"] = "compact"
        elif key == "result":
            init[1]["contract"]["status"] = "prohibited_edge"
        elif key == "order":
            init[0]["decision"]["order"].insert(0, "matched")
        else:
            init[0]["ctx"]["fit"]["channel_scope"]["basis"] = "starts_only"
        d, candidate = b._decision(tmp_path, init, train=True)
        assert candidate is init and d["use"] is None


def test_require_all_bindings_in_realized_graph_even_without_excitation(monkeypatch):
    checks = {
        "yes": {"eligible": True, "missing": []},
        "skip": {"eligible": True, "missing": ["z"]},
        "stale": {"eligible": False, "missing": []},
    }
    monkeypatch.setattr(b.audit, "check", lambda c, model: checks[model])
    trials = {
        k: {"model": k, "audit": deepcopy(v), "metrics": {"domains": []}}
        for k, v in checks.items()
    }
    trials["other"] = {"failure": "error"}
    trials["domain"] = deepcopy(trials["yes"])
    trials["domain"]["metrics"]["domains"] = ["violation"]
    assert list(b.common_trials({}, trials)) == ["yes"]
    trials["skip"]["audit"]["missing"].clear()
    with pytest.raises(ValueError, match="Changed graph audit"):
        b.common_trials({}, trials)


def schedule(monkeypatch):
    monkeypatch.setattr(b.prepare, "source", lambda _: ("prompt", []))
    variant = {
        "projected": "adjusted",
        "binding": {"semantic_status": "unresolved"},
        "obligations": [[["a", "b", "path"]]],
        "domains": {"a": "nonnegative"},
        "contract": {"domains": {"a": "nonnegative"}, "unvaried": []},
    }
    monkeypatch.setattr(b.role_options, "proposal", lambda *a: variant)
    return variant


def test_unexcited_or_domain_undetermined(tmp_path, monkeypatch):
    init = context()
    v = schedule(monkeypatch)
    monkeypatch.setattr(b.search, "fit", lambda *args: pytest.fail("Needless fit"))
    v["contract"]["unvaried"] = ["x"]
    d, result = b._decision(tmp_path, init, train=True)
    assert d["reason"] == "no_variation_for_every_binding" and result is init
    v["contract"]["domains"]["a"] = "unspecified"
    d, result = b._decision(tmp_path, init, train=True)
    assert d["reason"] == "inconsistent_domains" and result is init
    init[-1]["public"] = "other"
    with pytest.raises(ValueError, match="Different training"):
        b._decision(tmp_path, init, train=True)


def test_replay_selection_and_witness_protection(tmp_path, monkeypatch):
    init = context()
    v = schedule(monkeypatch)
    option = {
        "trials": {"k": {"model": "chosen"}},
        "contract": v["contract"],
        "artifact_sha256": "new",
    }
    monkeypatch.setattr(b.policy, "_compact", lambda *_: option)
    monkeypatch.setattr(b, "common_trials", lambda _, t: t)
    monkeypatch.setattr(
        b.search, "decision", lambda t: {"protected": "k" if t else None}
    )
    accept = {"accept": False}
    monkeypatch.setattr(b.selection, "compact", lambda *_: accept)
    d, chosen = b._decision(tmp_path, init, train=False)
    assert d["reason"] == "training_protection" and chosen is init
    accept["accept"] = True
    d, chosen = b._decision(tmp_path, init, train=False)
    assert chosen[-1]["model"] == "chosen"
    assert d["use"] == "compact" and d["binding"]["semantic_status"] == "unresolved"
    option["trials"].clear()
    d, chosen = b._decision(tmp_path, init, train=False)
    assert d["reason"] == "no_common_graph" and chosen is init
    option["contract"] = {}
    with pytest.raises(ValueError, match="Graph contract"):
        b._decision(tmp_path, init, train=False)


def test_all_attempts_keep_domains_and_no_silent_change_of_selection(
    tmp_path, monkeypatch
):
    init = context()
    monkeypatch.setattr(b.commands, "_parent", lambda _: init)
    result = {"choice": {"use": None, "domains": {"a": "nonnegative"}}}
    record = deepcopy(result) | {"artifact_sha256": "sealed"}
    monkeypatch.setattr(b, "sealed_read", lambda _: record)
    monkeypatch.setattr(b, "_record", lambda *a, **kw: (result, init))
    monkeypatch.setattr(
        b.policy,
        "one",
        lambda *a: {
            "attempts": {
                "earlier": {
                    "status": "forecast",
                    "predicted": {"a": [1, -1]},
                    "warnings": ["other"],
                },
                "demo": {"status": "failed"},
            }
        },
    )
    out = b.predict(tmp_path, [{}])
    assert out["new_hypotheses"] == "unresolved"
    assert out["forecasts"][0]["attempts"]["earlier"]["warnings"] == [
        "a outside nonnegative domain",
        "other",
    ]
    record["choice"]["use"] = "compact"
    with pytest.raises(ValueError, match="Changed role selection"):
        b.predict(tmp_path, [{}])
    with pytest.raises(ValueError, match="nonempty"):
        b.predict(tmp_path, [])
