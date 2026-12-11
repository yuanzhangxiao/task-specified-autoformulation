"""A staged training receipt drives the revision; confirmation cannot choose a model."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_fitted_direction_repair as runner


def public_fixture(tmp_path, monkeypatch):
    old, public = tmp_path / "upstream", tmp_path / "public"
    packet = public / "demo"
    packet.mkdir(parents=True)
    files = ("train.json", "proposer_prompt.txt", "specification.json")
    for name in files:
        (packet / name).write_text("synthetic")
    contract = {
        "benchmark_id": "demo",
        "targets": ["y"],
        "external_inputs": ["u"],
        "auxiliaries": [],
        "initialization_mode": "common_hidden_preparation",
        "target_domains": {},
        "requirements": [{"id": "effect", "text": "Increasing u promotes y."}],
        "required_paths": [
            {"requirement_id": "effect", "source": "u", "target": "y", "kind": "path"}
        ],
    }
    cfg = {
        "tasks": {"demo": "demo"},
        "reviewed_profiles": {"demo": "fixture"},
        "protocol": runner.staged.PATHWAY,
        "max_mean_nmse": 0.1,
        "max_revisions": 2,
        "sampled_domain_tolerance": 1e-8,
        "data_witness_tolerance_in_fitting_sd": 0.01,
        "practical_nmse_margin": 0.01,
    }
    plan = sealed_write(
        old / "plan.json",
        {
            "settings": cfg,
            "public_training": {
                "demo": {n: runner.staged.digest(packet / n) for n in files}
            },
            "reviewed_contracts": {"demo": content_hash(contract)},
        },
    )
    time = np.arange(10.0)
    data = {}
    for i in range(8):
        u = 0.4 * (i + 1) + time / 10
        y = i + np.r_[0, np.cumsum(u[:-1] + u[1:])]
        key = f"train_{i:03d}"
        data[key] = {
            "id": key,
            "time": time.tolist(),
            "supplied": {"u": u.tolist()},
            "targets": {"y": y.tolist()},
        }
    ids = sorted(data)
    split = {"fit": ids[::2], "diagnosis": ids[1::4], "confirmation": ids[3::4]}
    upstream = content_hash([plan["artifact_sha256"], "demo", contract, split])
    support = {
        "targets": ["y"],
        "supplied": ["u"],
        "memory": None,
        "fitted": False,
        "terms": {"y": [{"kind": "level", "channels": ["u"]}]},
        "pathway_routes": [{"requirement_id": "effect", "path": ["u", "y"]}],
    }
    support["id"] = runner.staged.generator._id(support)
    key = support["id"]
    model = deepcopy(support) | {"fitted": True}
    model["terms"]["y"][0]["coefficient"] = -1.0
    for n in ("bases-0", "bases-1"):
        sealed_write(
            old / "demo" / f"{n}.json", {"upstream": upstream, "result": [support]}
        )
    sealed_write(
        old / "demo" / "fits" / f"{key}.json",
        {
            "upstream": content_hash([upstream, support, "fit"]),
            "result": {"model": model},
        },
    )
    monkeypatch.setattr(runner.staged, "load_pathway_contract", lambda *_: contract)

    def load(_packet, split, _contract):
        assert split == "train"
        return data

    monkeypatch.setattr(runner.staged.release, "load_events", load)
    monkeypatch.setattr(
        runner.direction,
        "load_direction_rules",
        lambda _: [
            {
                "id": "effect",
                "source": "u",
                "driver": "u",
                "target": "y",
                "expected_sign": 1,
                "public_requirement": "Increasing u promotes y.",
                "interpretation": "Positive leading response.",
                "sign_basis": "Positive public source.",
                "kind": "causal_response",
            }
        ],
    )
    return old, public


def test_success_with_real_trajectory_checks_and_resume(tmp_path, monkeypatch):
    old, public = public_fixture(tmp_path, monkeypatch)
    root = tmp_path / "revision"
    result = runner.run(root, public, old, "demo")
    assert result["selected"] == "sign_only" and result["accepted"]
    assert not result["validation_opened"] and not result["test_opened"]
    parent, _, repaired = result["candidates"][:3]
    assert parent["directions"]["diagnosis"]["status"] == "fail"
    assert repaired["directions"]["confirmation"]["status"] == "pass"
    assert repaired["panels"]["confirmation"]["mean"] < 1e-16
    locked = sealed_read(root / "selection.json")
    assert result["selection_sha256"] == locked["artifact_sha256"]
    monkeypatch.setattr(
        runner.edits, "fit_repair", lambda *a, **k: pytest.fail("repeat fit")
    )
    assert runner.run(root, public, old, "demo") == result
    (public / "demo" / "train.json").write_text("changed")
    with pytest.raises(ValueError, match="training inputs"):
        runner.run(root, public, old, "demo")


def test_zero_direction_diagnostic_cannot_advance_or_use_confirmation():
    def row(key, eligible, status, loss):
        return {
            "id": key,
            "constrained": True,
            "model": {"terms": {"y": [{}]}},
            "panels": {"diagnosis": {"mean": loss, "hard_issues": []}},
            "eligible": {"fit": eligible, "diagnosis": eligible, "confirmation": True},
            "directions": {
                "diagnosis": {"findings": [{"id": "meal", "status": status}]}
            },
        }

    zero = row("zero", False, "unresolved", 0.001)
    finite = row("positive", False, "pass", 0.08)
    choice = runner.choose_on_diagnosis([zero, finite], "meal", 0.01)
    assert choice == {"selected": None, "diagnostic_id": "positive"}
    finite["eligible"]["fit"] = finite["eligible"]["diagnosis"] = True
    assert (
        runner.choose_on_diagnosis([zero, finite], "meal", 0.01)["selected"]
        == "positive"
    )


def test_mismatched_fit_split_receipt_is_rejected(tmp_path, monkeypatch):
    old, public = public_fixture(tmp_path, monkeypatch)
    (path,) = (old / "demo" / "fits").glob("*.json")
    value = sealed_read(path)
    path.unlink()
    sealed_write(path, {"upstream": "all-event refit", "result": value["result"]})
    with pytest.raises(ValueError, match="provenance"):
        runner.run(tmp_path / "revision", public, old, "demo")
