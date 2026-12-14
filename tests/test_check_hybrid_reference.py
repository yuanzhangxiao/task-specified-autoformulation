"""Regression checks use synthetic sealed inputs and never require an old run."""

from copy import deepcopy

import pytest

from scripts import check_hybrid_reference as check


@pytest.fixture
def replay(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "_routes", lambda _: {"task": "common"})
    old, root = tmp_path / "old", tmp_path / "new"
    monkeypatch.setattr(check.trial, "ROOT", old)
    contract = {"required_inputs": ["a"]}
    settings = {
        "inputs": {"task": {"contract": contract}},
        "abstentions": {"other": {"reason": "unsupported"}},
        "releases": {"task": "example", "other": "different"},
        "source": "archive",
        "runtime": {"python": "original"},
        "fit": {"max_evaluations": 10},
        "limits": [1],
    }
    spec = {"graph": {"x": ["a"]}, "formula": {"x": "a"}}
    job = {"task": "task", "index": 1, "spec": spec}
    plan = check.sealed_write(
        old / "plan.json", {"settings": settings, "jobs": {"job": job}}
    )
    fit = {
        "budget": settings["fit"],
        "evaluations": 2,
        "runtime_versions": settings["runtime"],
        "graph_sha256": check.content_hash(spec["graph"]),
        "formula_sha256": check.content_hash(spec["formula"]),
        "parameters": {},
    }
    check.sealed_write(
        old / "fits" / "job.json",
        {
            "upstream": check.content_hash([plan["artifact_sha256"], "job"]),
            "result": {
                "fit": fit,
                "choice": "parent",
                "audit": {"nmse": 0.01, "reasons": []},
            },
        },
    )
    _, decision = check.trial.run._decision(old, plan)
    lock = check.sealed_write(old / "frozen.json", decision)
    validation = [{"trajectory_id": "val_000"}]
    score = {
        "nmse": 0.2,
        "curves": [1.0, 2.0],
        "reasons": [],
        "training_reasons": [],
        "profile": {"status": "verified"},
    }
    scores = check.sealed_write(
        old / "scores.json",
        {
            "training": lock["artifact_sha256"],
            "scoring": check._scorers(),
            "tasks": {
                "task": {
                    "verified": True,
                    "contract": contract,
                    "leader": "job",
                    "validation": check.content_hash(validation),
                    "result": score,
                },
                "other": {"verified": False},
            },
        },
    )
    monkeypatch.setattr(check, "REFERENCE", scores["artifact_sha256"])
    settings = deepcopy(settings) | {"source": "new"}
    monkeypatch.setattr(
        check.trial, "inputs", lambda: (settings, {"task": ["training"]})
    )

    def events(packet, split):
        assert packet.name == "example" and split == "val"
        assert (root / "selection.json").is_file()
        return validation

    def outcome(packet, received, model, train, val):
        assert received == contract and model["spec"] == spec
        assert train == ["training"] and val == validation
        return score

    monkeypatch.setattr(check.trial.run.base, "events", events)
    monkeypatch.setattr(check.evaluation.prior, "_score", outcome)
    return root, settings, score


def test_original_replay_prepares_inputs_first_and_resumes(replay, monkeypatch):
    root, _, _ = replay
    archive = check.trial.ROOT
    read = check.sealed_read

    def guarded(path):
        if path.parent == archive:
            assert (root / "contracts.json").is_file()
            if path.name == "scores.json":
                assert (root / "selection.json").is_file()
        return read(path)

    monkeypatch.setattr(check, "sealed_read", guarded)
    summary = check.run(root)
    assert summary["verified"] == summary["receipts"] == 1
    assert summary["runtime_matches"] and not summary["source_matches"]
    monkeypatch.setattr(check, "_replay", lambda *_: pytest.fail("Repeated replay"))
    assert check.run(root) == summary
    with pytest.raises(ValueError, match="read-only"):
        check.run(archive)


@pytest.mark.parametrize("change", ["contract", "runtime", "reference", "receipt"])
def test_inputs_and_archive_are_immutable(replay, change, monkeypatch):
    root, settings, _ = replay
    if change == "contract":
        settings["inputs"]["task"]["contract"]["required_inputs"] = []
    elif change == "runtime":
        settings["runtime"]["python"] = "different"
    elif change == "reference":
        monkeypatch.setattr(check, "REFERENCE", "wrong")
    else:
        (check.trial.ROOT / "fits" / "job.json").write_text("{}")
    with pytest.raises(ValueError):
        check.run(root)
    assert not (root / "summary.json").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"profile": {"status": "failed"}},
        {"reasons": ["invalid"]},
        {"training_reasons": ["invalid"]},
        {"nmse": 0.2001},
        {"nmse": float("nan")},
        {"curves": [2.0, 1.0]},
    ],
)
def test_no_partial_credit_for_changed_predictions(replay, change):
    root, _, score = replay
    score.update(change)
    with pytest.raises(ValueError, match=r"Unverified|Changed audit"):
        check.run(root)
    assert not (root / "summary.json").exists()


def test_changed_dispatcher_stops_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(check.trial.run.base, "PUBLIC", tmp_path)
    monkeypatch.setattr(check.trial.run.base, "events", lambda *_: [])
    (tmp_path / "proposer_prompt.txt").write_text("Public instruction")
    monkeypatch.setattr(check.prose_reader, "incumbent", lambda *_: ("roles", {"x": 1}))
    settings = {"releases": {"a": "."}, "inputs": {"a": {"contract": {"x": 1}}}}
    assert check._routes(settings) == {"a": "roles"}
    settings["inputs"].clear()
    with pytest.raises(ValueError, match="dispatcher"):
        check._routes(settings)
