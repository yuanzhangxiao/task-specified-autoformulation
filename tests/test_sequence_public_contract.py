"""Check the public-only boundary and replay the entire sequence without a GPU."""

import json

import pytest

from scripts import sequence_public_contract as seq

TEXT = """A. Task specification
The primary objective is to recover the following task-required mechanism:
- a delayed pathway through which u(t) contributes to y(t).

B. Available data
Target channels:
- y(t): primary stored quantity
Supplied auxiliaries:
- none
Declared external inputs:
- u(t): driving signal
Use these supplied inputs in continuous-time equations.

C. Modeling requirements
3. Use shared equations and parameters.
4. Provide causal initialization.
D. Constraints
An unrelated property.
F. Required response
Formatting guidelines."""
ROWS = [
    {
        "trajectory_id": "train_03",
        "inputs": {"u": [4.253]},
        "targets": {"y": [7.612]},
        "auxiliaries": {},
        "covariates": {},
    }
]
INV = {"u": "input_required", "y": "target"}
INIT = {"initialization": "causal"}
REL = {
    "m1": {
        "kind": "delayed_path",
        "driver": "u",
        "endpoint": "y",
        "stock": "none",
        "baseline": "none",
    }
}


def body(packet):
    return json.loads(packet["messages"][-1]["content"])


def test_public_sections_and_sequential_context():
    req = seq.inventory(TEXT, ROWS)
    assert body(req)["channels"] == ["u", "y"]
    assert "Formatting" not in str(req) and "7.612" not in str(req)
    assert "causal initialization" not in str(req)
    h = {"inventory": INV}
    policy = seq.followup("initialization", TEXT, ROWS, h)["initialization"]
    assert body(policy)["inventory"] == INV
    assert "Provide causal initialization." in str(policy)
    assert "Formatting" not in str(policy)
    h["initialization"] = INIT
    relation = seq.followup("mechanisms", TEXT, ROWS, h)["m1"]
    assert body(relation)["initialization"] == "causal"
    assert body(relation)["inventory"] == INV
    h["inventory"] = INV | {"u": "target"}
    changed = seq.followup("mechanisms", TEXT, ROWS, h)["m1"]
    assert body(changed)["column_group_discrepancies"] == {"u": "external_inputs"}
    assert seq.assemble(TEXT, ROWS, h, {"m1": REL})["status"] == "inventory"
    assert seq.assemble(TEXT, ROWS, h, {"m1": None})["status"] == "invalid"
    with pytest.raises(ValueError, match="training"):
        seq.inventory(TEXT, [ROWS[0] | {"trajectory_id": "test_001"}])


def test_unsectioned_text_occurs_once():
    text = "Predict the local stock. Initial level supplied."
    history = {"inventory": INV, "initialization": INIT}
    request = seq.followup("mechanisms", text, ROWS, history)["m1"]
    assert str(body(request)).count(text) == 1
    assert seq.sections(text) == (text, "")


def test_cached_sequence_blocks_on_missing_and_detects_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(seq, "cases", lambda: {"example": ("example", TEXT, ROWS)})
    first, _ = seq.stage(tmp_path, "inventory")
    assert first == seq.stage(tmp_path, "inventory")[0]
    with pytest.raises(ValueError, match="Incomplete"):
        seq.stage(tmp_path, "initialization")
    predictions = {"inventory": INV, "initialization": INIT, "mechanisms": REL}
    monkeypatch.setattr(seq.transport, "audit", lambda _: {"p00": {"status": "valid"}})
    monkeypatch.setattr(
        seq.transport, "responses", lambda path: {"p00": predictions[path.name]}
    )
    result = seq.freeze(tmp_path)
    model = result["tasks"]["example"]
    assert model["status"] == "executable"
    assert model["reply"] == INIT | {"inputs": {"u": "required"}} | REL
    assert result == seq.freeze(tmp_path)
    predictions["initialization"] = {"initialization": "common_hidden"}
    with pytest.raises(ValueError, match="Different batch"):
        seq.freeze(tmp_path)


def test_follower_reuses_intent_and_never_replaces_failed_job(monkeypatch, tmp_path):
    from scripts import run_sequence_aces as run

    (tmp_path / "inventory").mkdir()
    (tmp_path / "inventory" / "index.json").write_text("prepared")
    fetched, submitted, reviews = set(), [], []
    monkeypatch.setattr(run.seq, "stage", lambda _, s: ({"artifact_sha256": s}, {}))
    monkeypatch.setattr(run.seq, "review", lambda _: reviews.append(True))
    monkeypatch.setattr(
        run.transport,
        "audit",
        lambda path: {
            "p00": {"status": "valid" if path.name in fetched else "pending"}
        },
    )
    monkeypatch.setattr(
        run,
        "remote_status",
        lambda p: "FAILED" if p.name == "initialization" else "COMPLETED",
    )

    def remote(path, action):
        if action == "submit":
            submitted.append(path.name)
        elif action == "fetch":
            fetched.add(path.name)
        else:
            pytest.fail(action)

    monkeypatch.setattr(run.transport, "remote", remote)
    with pytest.raises(RuntimeError, match="FAILED"):
        run.follow(tmp_path, float("inf"))
    assert submitted == ["initialization"] and not reviews
    monkeypatch.setattr(run, "remote_status", lambda _: "COMPLETED")
    run.follow(tmp_path, float("inf"))
    run.follow(tmp_path, float("inf"))
    assert submitted == ["initialization", "mechanisms"]
    assert fetched == set(seq.STEPS)
    assert len(reviews) == 2


def test_sacct_records_bound_to_manifest(tmp_path, monkeypatch):
    from scripts import run_sequence_aces as run

    monkeypatch.setattr(
        run.transport.worker, "load_manifest", lambda _: {"prompt": "x"}
    )
    out = []

    def read(args, **kwargs):
        assert args[-1].startswith("sacct -X")
        return out.pop(0)

    monkeypatch.setattr(run.subprocess, "check_output", read)
    out.extend(["", "23|RUNNING", "23|PENDING\n24|RUNNING"])
    assert run.remote_status(tmp_path) == "UNCONFIRMED"
    assert run.remote_status(tmp_path) == "RUNNING"
    with pytest.raises(ValueError, match="Ambiguous"):
        run.remote_status(tmp_path)


def test_one_relationship_can_cost_multiple_fields():
    from scripts.report_sequence_contract import _measures

    task = INIT | {"inputs": {"u": "required"}} | REL
    response = task | {"m1": REL["m1"] | {"endpoint": "x", "kind": "path"}}
    assert _measures(response, task) == {
        "Input use": (1, 1),
        "Initialization": (1, 1),
        "Complete mechanisms": (0, 1),
        "All earlier fields correct": (0, 1),
    }
    assert _measures({}, task)["Input use"] == (0, 1)
