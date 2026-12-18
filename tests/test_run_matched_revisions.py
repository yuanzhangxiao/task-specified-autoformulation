"""Exercise comparison dispatch, shared ceilings and sealed resume."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import run_matched_revisions as run
from tests.test_matched_level_refit import ordinary as ordinary
from tests.test_run_coupled_refits import system as system

__all__ = ["ordinary", "system"]


def _packet(data):
    base = {k: data[k] for k in ("contract", "fit", "spec")} | {
        "status": "selected",
        "id": "p1",
        "guarded": True,
        "pin": "fixture",
        "layout": {
            "initial": list(data["fit"]["scales"]),
            "inputs": list(data["train"][0]["inputs"]),
            "auxiliaries": [],
            "covariates": [],
        },
    }
    return data | {
        "model": base | {"artifact_sha256": content_hash(base)},
        "work": {"search_calls": 45},
        "route": "warning",
        "choice_sha256": "first",
        "packet_sha256": "second",
        "omitted": data.get("omitted", []),
    }


def test_matched_cost_includes_control_probes_and_replay(ordinary, tmp_path):
    p = _packet(ordinary)
    before = deepcopy(p)
    d, times = run.compare(p, tmp_path)
    assert d["status"] == "challenger_supported"
    assert (
        d["arms"]["baseline"]["model"]
        == before["model"]
        == d["arms"]["control"]["model"]
    )
    assert d["arms"]["revision"]["changed"]
    assert d["control_work"]["batches"] >= d["control_calls"] > 0
    assert (
        d["total_work"]["batches"]
        > d["control_work"]["batches"] + d["screen_calls"] + d["revision_calls"]
    )
    assert (
        0 < times["control_cpu"] < times["total_cpu"] < run.POLICY["budget"]["seconds"]
    )
    assert before == p
    with pytest.raises(ValueError, match="Incompatible"):
        run._admit(
            p, {"fit": p["fit"], "seed": p["seed"], "spec": p["spec"]}, "revision"
        )


def test_no_edit_when_only_reparametrization_is_needed(system, tmp_path):
    packet = _packet(system) | {"numerical_agreement": True}
    out, _ = run.compare(packet, tmp_path)
    assert out["status"] == "below_threshold"
    assert not out["arms"]["revision"]["changed"]
    assert out["details"]["control"]["agreement"]
    assert out["details"]["focus"] == "y"


def test_no_cost_reset_between_control_and_revision(ordinary, tmp_path, monkeypatch):
    p = _packet(ordinary)
    ref, _ = run.compare(p, tmp_path)
    spent = ref["control_work"]["batches"]
    for bound in (1, spent + 1):
        monkeypatch.setitem(run.POLICY, "budget", {"seconds": 30, "batches": bound})
        out, _ = run.compare(p, tmp_path)
        assert out["total_work"]["batches"] == bound
        assert out["status"] == "rollout_batch_limit"
        assert (
            out["arms"]["revision"]["model"]
            == out["arms"]["control"]["model"]
            == p["model"]
        )
        assert out["control_work"]["batches"] == min(bound, spent)


def test_unchanged_routes_and_label_resume(ordinary, monkeypatch, tmp_path):
    p = _packet(ordinary) | {"route": "original"}
    monkeypatch.setattr(run.matched_locks, "load", lambda *a: p)
    result = run._job(tmp_path, tmp_path, "fixture/full", "x", "first")
    assert result == sealed_read(tmp_path / "fixture/full/decision.json")
    monkeypatch.setattr(run.matched_locks, "load", lambda *a: pytest.fail("reloaded"))
    assert result == run._job(tmp_path, tmp_path, "fixture/full", "x", "first")
    with pytest.raises(ValueError, match="Stale"):
        run._job(tmp_path, tmp_path, "fixture/full", "different", "first")
    abstain, _ = run.compare({"route": "abstain", "work": {}}, tmp_path)
    assert all(v["model"] is None for v in abstain["arms"].values())
