"""End-to-end isolation and reproducibility of the synthetic transfer panel."""

import json

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_transfer_panel as cli


def _unexpected(*args, **kwargs):
    pytest.fail("Unexpected computation across a stage boundary")


def test_panel_locks_before_forecasts_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.panel, "cases", lambda: ["linear"])
    monkeypatch.setattr(cli, "_source_identity", lambda: "stable")
    with monkeypatch.context() as block:
        block.setattr(cli.panel, "audit_case", _unexpected)
        manifest = cli.run(tmp_path, "train")
    assert not manifest["promoted"]
    record = tmp_path / "training/linear/result.json"
    result = cli.sealed_read(record)["result"]
    assert result["proposal"]["common"]
    for route in ["direct", "filtered"]:
        proposal = result["proposal"]["generated"][route]
        assert len(proposal["paths"]) == 1 and not proposal["preflight"]["reasons"]
        natural = result["routes"][route]["groups"]["natural"]
        assert natural["diagnostic"]["reviews"] == []
        assert set(natural["roster"]) == {"equal", "emphasis"}
    direct = result["routes"]["direct"]["groups"]
    assert set(direct["stress"]["roster"]) == {"original", "raised"}
    assert "stress" not in result["routes"]["filtered"]["groups"]
    for fn in ("estimate", "propose"):
        monkeypatch.setattr(cli.study, fn, _unexpected)
    assert cli.run(tmp_path, "train") == manifest
    monkeypatch.setattr(cli.study, "train_panel", _unexpected)
    audit = cli.run(tmp_path, "audit")
    assert audit["training"] == manifest["artifact_sha256"] and not audit["promoted"]
    groups = audit["cases"]["linear"]["groups"]
    assert groups["direct/natural"]["equal"]["nmse"] < 1e-10
    assert all(r["passed"] for r in groups["direct/natural"].values())
    assert not any(r["passed"] for r in groups["direct/stress"].values())
    monkeypatch.setattr(cli.audit, "score", _unexpected)
    assert cli.run(tmp_path, "audit") == audit
    monkeypatch.setattr(cli.panel, "audit_case", _unexpected)
    record.write_text(json.dumps(cli.sealed_read(record) | {"result": {}}))
    with pytest.raises(ValueError, match="artifact digest"):
        cli.run(tmp_path, "audit")
    monkeypatch.setattr(cli, "_source_identity", lambda: "changed")
    with pytest.raises(ValueError, match="Different experiment plan"):
        cli.run(tmp_path, "audit")


def test_partial_training_never_opens_audit(tmp_path, monkeypatch):
    plan = cli._plan()
    sealed_write(tmp_path / "plan.json", plan)
    sealed_write(
        tmp_path / "training.json",
        {"plan": content_hash(plan), "results": {"linear": "one"}, "promoted": False},
    )
    monkeypatch.setattr(cli.panel, "audit_case", _unexpected)
    with pytest.raises(ValueError, match="Incomplete"):
        cli.run(tmp_path, "audit")


def test_unsupported_graph_and_unsettled_reference(monkeypatch):
    c, rows = cli.panel.train_case("linear")
    monkeypatch.setattr(cli.study, "propose", lambda *_: {"generated": {}})
    monkeypatch.setattr(cli.study, "estimate", _unexpected)
    result = cli.study.train_panel(c, rows, lambda _, fn: fn())
    assert all(g["status"] == "unsupported" for g in result["routes"].values())
    fits = {"equal": {"settled": False}, "emphasis": {"settled": True}}
    for stress in (True, False):
        assert cli.study._source(None, None, fits, stress) is None


def test_stress_preserves_rest_and_uses_graph_roles():
    c, rows = cli.panel.train_case("linear")
    renames = {"source": "signal", "receiver": "response", "drive": "pulse"}

    def rename(obj):
        if isinstance(obj, dict):
            return {rename(k): rename(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [rename(v) for v in obj]
        return renames.get(obj, obj)

    for row in rows:
        row["targets"], row["inputs"] = rename(row["targets"]), rename(row["inputs"])
    for key in (
        "targets",
        "target_domains",
        "units",
        "external_inputs",
        "required_inputs",
    ):
        c[key] = rename(c[key])
    for p in c["required_paths"]:
        for key in ("source", "target"):
            p[key] = rename(p[key])
    candidate = cli.study.propose(c, rows)["generated"]["direct"]
    (path,) = candidate["paths"]
    engine = cli.study.indirect_refit._engine(c, candidate["spec"], rows, 4)
    params = dict.fromkeys(engine.spec["formula"]["parameters"], 1.0)
    controls = cli.study._stress(engine, path, params)
    original, raised = controls["original"], controls["raised"]
    assert original[path["gain"]] == pytest.approx(0.72)
    (bias,) = path["nuisance"]
    assert original[bias] + original[path["gain"]] / path["input_scale"] == (
        pytest.approx(1 + 1 / path["input_scale"])
    )
    assert [raised[k] for k in params if original[k] != raised[k]] == [1.06]
    assert set(params.values()) == {1.0}


def test_audited_roster_links_each_start_and_excludes_bad_terminals(monkeypatch):
    fit = {"parameters": {"k": 1}}
    spec = {"graph": {}, "formula": {}}
    check = {
        "passed": True,
        "terminal_matches": True,
        "family": "f",
        "start": 0,
        "fit_sha256": content_hash(fit),
    }
    row = {
        "arm": "equal",
        "checkpoint": "abc",
        "audited": [check, check | {"start": 1, "terminal_matches": False}],
    }
    child = {"family": "f", "trials": [{"fit": fit}], "spec": spec}
    records = {"abc": {"paths": [{"children": [child]}]}}
    ref = {"receiver": "abc", "family": "f", "donor": "other"}
    joint = {
        "mode": "fixed_source",
        "start": 0,
        "status": "review_fit",
        "terminal_check": {"status": "review_fit"},
        "fit": fit,
        "repeat_swap": {"status": "replayed", "changed": {}},
    }
    trials = [joint, joint | {"start": 1, "terminal_check": {"status": "lost"}}]
    diag = {
        "reviews": [ref | {"trials": trials}],
        "menu": [{"swap": ref | {"changed": {"k": 2}}}],
    }
    monkeypatch.setattr(cli.study.solver, "_effective_sources", lambda *_: [])
    args = ({"branches": [row]}, records, diag)
    roster = dict(cli.study._nominees(*args))
    assert set(roster) == {
        "equal/f/0",
        "equal/f/0/other/swap",
        "equal/f/0/other/fixed_source/0",
    }
    swap = roster["equal/f/0/other/swap"]
    assert swap["diagnostic_only"] and swap["fit"]["parameters"]["k"] == 2
    assert fit["parameters"]["k"] == 1
    assert roster["equal/f/0/other/fixed_source/0"]["baseline"] == "equal/f/0"
    check["fit_sha256"] = "altered"
    with pytest.raises(ValueError, match="differs"):
        dict(cli.study._nominees(*args))
