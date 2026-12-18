"""End-to-end checks on a synthetic paired problem without benchmark names."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import align_selective_edits as aligned
from scripts import audit_selective_edits as audit
from scripts import prepare_selective_edits as prepare
from scripts import refit_selective_edits as match
from scripts import screen_selective_edits as screen
from tests.test_run_coupled_refits import _evidence, _feedback
from tests.test_run_coupled_refits import system as system
from tests.test_sensitivity_refit import _latent

__all__ = ["system"]


def _data(system):
    p = _latent(system)
    ev = _evidence(p)
    choice = screen.refit.screen(p, p, ev, _feedback())
    return {"packet": p, "original": p, "evidence": ev, "choice": choice, "budget": 100}


def test_withhold_when_parent_cannot_be_authenticated(system, tmp_path):
    data = _data(system)
    path = tmp_path / "fixture"
    sealed_write(path / "packet.json", {"result": data})
    with pytest.raises(ValueError, match="Unverified"):
        screen.packet_at(tmp_path, "fixture", "not_the_digest")
    with pytest.raises(ValueError, match="Invalid parent label"):
        screen.packet_at(tmp_path, "../fixture", content_hash(data))
    plan = {
        "training_only": True,
        "changes_decisions": False,
        "coverage": "x",
        "budget": 12,
    }
    report = plan | {"artifact_sha256": "test"}
    windows = {
        "source": "test",
        "changes_decisions": False,
        "training_only": True,
        "extra_epsilon": 1e-11,
    }
    prepare.validate_sources(plan, report, windows, {"artifact_sha256": "x"})
    with pytest.raises(ValueError):
        prepare.validate_sources(
            plan, report, windows | {"training_only": False}, {"artifact_sha256": "x"}
        )


def test_reject_wrong_setting_and_frozen_gain(system):
    d = _data(system)
    edit = screen.neutral_edits.menu(d["packet"], d["choice"]["focus"])[0]
    nonzero = edit | {"parameters": edit["parameters"] | {edit["gain"]: 0.01}}
    with pytest.raises(ValueError):
        screen.embed(d["packet"], nonzero)
    with pytest.raises(ValueError):
        screen.score(d | {"choice": d["choice"] | {"metrics": []}}, edit)
    assert aligned._controls(d, {"agreement": False}) is None


def test_nested_comparison_keeps_sufficient_parent_and_resumes(
    system, monkeypatch, tmp_path
):
    """The parent already has a missing gain correction. No edit is necessary."""
    for module in (screen, aligned, match):
        monkeypatch.setattr(module, "ProcessPoolExecutor", ThreadPoolExecutor)
    d = _data(system)
    label = "fixture"
    source, probes, fits, nominal, out = [
        tmp_path / n for n in ("in", "screen", "fits", "audit", "aligned")
    ]
    sealed_write(source / label / "packet.json", {"result": d})
    sealed_write(
        source / "parents.json",
        {
            "training_only": True,
            "changes_decisions": False,
            "records": {label: content_hash(d)},
        },
    )
    results = screen.run(source, probes, 1)
    row = results["results"][label]
    assert row["choice"]["status"] == "nominated"
    assert all(s["calls"] == 5 for s in row["probes"])
    with pytest.raises(ValueError, match="Different menu"):
        match._prepare(d, row | {"choice": {"edit": None}}, results["menus"][label])
    match.run(source, probes, fits, 1)
    first = audit.run(source, probes, fits, nominal)
    assert first["results"][label]["status"] == "keep_incumbent"
    report = aligned.run(source, probes, out, 1)
    assert report["results"][label]["status"] == "keep_incumbent"
    summary = sealed_read(out / label / "comparison.json")["result"]
    assert not summary["change_locked_decision"]
    assert len(summary["control"]) == len(summary["challenger"]) == 2
    for c, t in zip(summary["control"], summary["challenger"], strict=True):
        assert c["initial"].items() <= t["initial"].items()
        assert c["budget"] == t["budget"] == 100
        assert c["replayed"] and t["replayed"]
    monkeypatch.setattr(
        audit.solver, "optimize", lambda *_: pytest.fail("unexpected refit")
    )
    assert aligned.run(source, probes, out, 1) == report
    assert screen.run(source, probes, 1) == results
