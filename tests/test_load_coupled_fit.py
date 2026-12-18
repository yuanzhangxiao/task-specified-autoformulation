"""The strict replay uses one locked complement and its own pair of starts."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import load_coupled_fit as reader
from tests.test_compensating_paths import _readouts
from tests.test_compensation_rehearsal import _success


def test_uses_fold_receipts_only_and_rejects_a_different_parent(tmp_path):
    label = "transfer/fold-2"
    p = {
        "label": label,
        "choice_sha256": "original",
        "status": "ready",
        "contract": {},
        "report": {"nmse": 0.25},
        "numerical_agreement": True,
        "omitted": ["train_2"],
    }
    root = tmp_path / "verified"
    code = {"source": "source", "scripts": {}, "policy": reader.study.paths.POLICY}
    plan = sealed_write(root / "plan.json", code)["artifact_sha256"]
    pin = content_hash([plan, label, p["choice_sha256"]])
    ext = {"key": "k"}
    model = {"contract": {}, "pin": content_hash([pin, "extra", {}, ext]), "spec": {}}
    model["artifact_sha256"] = content_hash(model)
    choice = {
        "audit": {"selected": "extra", "arms": {"extra": {"extension": ext}}},
        "model": model,
        "status": "revised",
        "original_nmse": 0.25,
        "omitted": p["omitted"],
    }
    sealed_write(root / label / "selection.json", {"upstream": pin, "result": choice})
    saved = sealed_write(
        root / label / "choice.json",
        choice | {"original": p["choice_sha256"], "plan": plan},
    )
    lock = sealed_write(
        root / "locked.json",
        {"choices": {label: saved["artifact_sha256"]}, "plan": plan},
    )
    phases = tmp_path / "phases"
    binding = sealed_write(
        phases / "plan.json",
        {"code": code, "lock": lock["artifact_sha256"], "policy": reader.phases.POLICY},
    )
    key = content_hash([binding, saved["artifact_sha256"]])
    result = {"status": "diagnostic", "arms": {"all_levels": {"agreement": True}}}
    sealed_write(phases / label / "audit.json", {"upstream": key, "result": result})
    assert reader._sources(p, tmp_path) == (saved, phases / label, key, result)
    for change in (
        {"choice_sha256": "other"},
        {"omitted": []},
        {"status": "abstain"},
        {"expanded_sha256": "already expanded"},
    ):
        with pytest.raises(ValueError):
            reader.expanded(p | change, tmp_path)


def test_zero_gain_reproduces_restricted_reference(monkeypatch):
    parent, evidence = _readouts()
    parent.scales = {}
    spec, edit = reader.study.paths.extend(parent, evidence, ["meter"])
    restricted = {
        "fit": {"parameters": parent.spec["formula"]["parameters"]},
        "nmse": 0.25,
    }
    p = {
        "contract": parent.contract,
        "train": [],
        "fit": {"rk4_substeps": 2},
        "seed": 0,
        "spec": parent.spec,
        "curves": [],
        "report": {},
        "restricted": restricted,
    }
    joint = {"agreement": True, "attempts": [{"collateral": ["meter"]}] * 2}
    choice = {
        "model": {"spec": spec},
        "evidence": evidence,
        "audit": {
            "selected": "extra",
            "arms": {"joint": joint, "extra": {"extension": edit}},
        },
    }
    original = deepcopy(p)
    monkeypatch.setattr(reader.study.protected, "_engine", lambda *a: parent)
    monkeypatch.setattr(reader.study.paths, "identify", lambda *a: evidence)
    monkeypatch.setattr(
        reader.phases.feedback_windows, "assess", lambda *a, **kw: {"selection": {}}
    )
    monkeypatch.setattr(reader.phases.feedback_limits, "Limits", lambda *a: None)
    monkeypatch.setattr(
        reader.release,
        "_check",
        lambda e, params: {"nmse": 0.25, "fit": {"parameters": params}},
    )
    ref = reader._graph(p, choice)[1]
    assert ref["fit"]["parameters"] == restricted["fit"]["parameters"] | {
        edit["key"]: 0.0
    }
    assert p == original
    restricted["nmse"] = 1.25
    with pytest.raises(ValueError, match="zero gain"):
        reader._graph(p, choice)


def test_both_strict_terminals_are_replayed_and_checked(tmp_path, monkeypatch):
    starts = [{"gain": 2.0, "extra": 0.0}, {"gain": 1.0, "extra": 1.0}]
    trial = {"parameters": starts[1], "keys": ["gain", "extra"]}
    selected = {"extension": {"key": "extra"}, "best": 0, "attempts": [{"shot": trial}]}
    choice = {
        "audit": {"selected": "extra", "arms": {"extra": selected}},
        "model": {"fit": {"parameters": starts[1]}},
        "evidence": {"nomination": {"route": {"upstream_gain": "gain"}}},
    }
    p = {
        "fit": {"parameters": {"gain": 2.0}},
        "report": {},
        "restricted": {},
        "original": {},
        "curves": [],
    }
    rows = _success()
    attempts = []
    for i, row in enumerate(rows):
        shot = trial | {"success": True, "initial": starts[i], "calls": 8}
        row.update(shot=shot, initial=starts[i])
        attempts.append({k: v for k, v in row.items() if k != "report"})
        tag = tmp_path / f"all_levels-{i}"
        sealed_write(tag.with_suffix(".json"), {"upstream": "key", "result": shot})
        sealed_write(
            tag.with_name(tag.name + "-check.json"),
            {"upstream": content_hash(["key", shot]), "result": row},
        )
    seen = []

    def recheck(engine, limits, curves, refs, evidence, shot, levels, index):
        assert levels and len(refs) == 3 and shot == rows[index]["shot"]
        seen.append(index)
        return rows[index]

    monkeypatch.setattr(reader.phases, "_recheck", recheck)
    args = (tmp_path, "key", {"attempts": attempts}, SimpleNamespace(), None, p, choice)
    assert reader._starts(*args) == rows and seen == [0, 1]
    rows[1]["violations"].append("new violation")
    with pytest.raises(ValueError, match="terminal replay"):
        reader._starts(*args)


def test_bounds_follow_the_original_gain_sign_and_timescale():
    e = SimpleNamespace(rows=[SimpleNamespace(time=[0, 1, 2, 3])])
    route = {"upstream_gain": "coefficient", "log_rate": "decay"}
    initial = {"coefficient": -4.0, "decay": -0.5}
    assert reader._within_bounds(e, route, initial, initial)
    for change in (
        {"coefficient": 0.01},
        {"coefficient": -5.0},
        {"decay": -2.0},
        {"decay": 0.01},
    ):
        assert not reader._within_bounds(e, route, initial, initial | change)
