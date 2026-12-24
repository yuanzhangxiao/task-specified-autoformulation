"""Run a complete artificial two-call campaign on an invented public packet."""

import json

import numpy as np
import pytest

from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker
from scripts.transfer_hybrid import campaign, fit, issue, train
from scripts.transfer_hybrid import records as r


def exchange(_url, body):
    if "states" in body["response_format"]["json_schema"]["schema"]["properties"]:
        message = {
            "states": [
                {
                    "driver": "x1",
                    "mode": "lag",
                    "sign": "open",
                    "doubling": "more",
                    "name": "retained stimulus",
                    "hypothesis": "<do not use>",
                }
            ]
        }
    else:
        message = {"h1": ["atan(A*X)", "open()"]}
    return {
        "model": body["model"],
        "usage": {"total_tokens": 36, "completion_tokens": 16},
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(message)}}
        ],
    }


def fake_campaign(root, design):
    first = None
    for step in ("states", "forms"):
        label, pin, batches, _ = campaign.stage(root, design, first)
        assert label == step
        for job in batches:
            with delivery.use_adapter():
                worker.run(root / "jobs" / job, "http://127.0.0.1:8181", exchange)
        if not first:
            first = campaign.audit(root, design, None, pin)
        else:
            second = campaign.audit(root, design, first, pin)
    return first, second


def test_no_truth_required_to_train_lock_and_issue(tmp_path):
    key = "a" * 24
    x = np.random.default_rng(231).normal(size=(4, 64, 1))
    y = 0.1 + x[..., 0] ** 2
    a = r.save(
        tmp_path / "train" / (key + ".npz"), x=x, y=y, groups=np.zeros(len(x), int)
    )
    b = r.save(tmp_path / "command" / (key + ".npz"), x=x[:2] * 1.2)
    entry = {
        "training": a,
        "command": b,
        "answers": "f" * 64,
        "description": "Stimulus and sensation",
        "cut": 0,
        "dt": 1.0,
    }
    pin = ids.write(tmp_path / "design.json", {"plan": r.REG, "cases": {key: entry}})[
        ids.DIGEST
    ]
    first, second = fake_campaign(tmp_path, pin)
    assert not (tmp_path / "vault").exists()
    result = train.run(tmp_path, pin, first, second)
    assert train.run(tmp_path, pin, first, second) == result
    assert train.run(tmp_path, pin, first, second, redo=True) == result
    history = ids.read(tmp_path / "decisions.json", result)
    rec = ids.read(tmp_path / "decisions" / (key + ".json"), history["results"][key])
    assert "<do not use>" not in str(rec)
    assert set(rec["primary"]) == set(train.POLICIES)
    assert {s["arms_cost"]["calls"] for s in rec["prefix"].values()} == {rec["common"]}
    issued = issue.issue(tmp_path, pin, result)
    verify = issue.confirm(tmp_path, pin, result, issued)
    assert len(verify["cases"][key]["details"]["paired"]) == 6
    assert not (tmp_path / "vault").exists()
    changed = tmp_path / "issued" / (key + ".npz")
    changed.write_bytes(changed.read_bytes() + b"x")
    with pytest.raises(ValueError, match="Conflicting"):
        issue.confirm(tmp_path, pin, result, issued)
    with pytest.raises(ValueError):
        iss = issue.issue(tmp_path, pin, "c" * 64)
        assert iss
    with pytest.raises(ValueError):
        train.run(tmp_path, pin, second, first)


def test_booking_and_separation_are_mandatory():
    with pytest.raises(ValueError, match="Unmatched"):
        train.paired(None, {})
    p = dict.fromkeys(train.POLICIES, fit.EMPTY)
    p["L617"] = fit.Proposal([{}], {})
    with pytest.raises(ValueError, match="hypotheses"):
        train.paired(None, p)
    v = np.array([[0.9, 0.2], [2.0, 0.3]])
    gap = issue.normgap(v, np.zeros_like(v), 0.5)
    assert gap["event"] == 1 and gap["tick"] == 0 and gap["peak"] == 4
    assert gap["left"] == 2 and gap["right"] == 0
