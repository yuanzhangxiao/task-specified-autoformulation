"""Training-only replay controls and resumable fit-start sensitivity."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import check_response_starts as check


def _setup(tmp_path, monkeypatch):
    task, index = "arbitrary", 2
    source, root = tmp_path / "old", tmp_path / "new"
    public = tmp_path / "public"
    public.mkdir()
    (public / "proposer_prompt.txt").write_text("observed")
    rows = [{"trajectory_id": "train_1"}]
    contract = {"targets": ["y"]}
    spec = {"equation": "y"}
    key = "arbitrary-02"
    result = {"choice": "parent", "initial": {"nmse": 0.3, "reasons": []}}
    config = {
        "protocol": "common-construction-1",
        "fit": {"seed": 40, "starts": 2},
        "limits": [1, 3],
        "inputs": {
            task: {
                "prompt": content_hash("observed"),
                "training": content_hash(rows),
                "contract": contract,
            }
        },
    }
    plan = sealed_write(
        source / "plan.json", {"settings": config, "jobs": {key: {"spec": spec}}}
    )
    receipt = sealed_write(
        source / "fits" / f"{key}.json",
        {"upstream": content_hash([plan["artifact_sha256"], key]), "result": result},
    )
    sealed_write(
        source / "frozen.json",
        {
            "plan": plan["artifact_sha256"],
            "receipts": {key: receipt["artifact_sha256"]},
        },
    )

    def events(packet, split):
        assert split == "train" and packet == public
        return rows

    def generate(c, data, limit):
        assert data == rows and c == contract and limit == 3
        return {"shortlist": [{}, {"spec": spec}, {}]}

    study = check.study
    monkeypatch.setattr(study.base, "PUBLIC", tmp_path)
    monkeypatch.setattr(study.base, "TASKS", {task: "public"})
    monkeypatch.setattr(study.base, "events", events)
    monkeypatch.setattr(study.common_prompt, "interpret", lambda *args: contract)
    monkeypatch.setattr(study.search, "generate", generate)
    monkeypatch.setattr(check, "_code", lambda: {"version": 1})
    return (root, source, task, index, 3), result


def test_start_resume_keeps_declined_fit(tmp_path, monkeypatch):
    args, original = _setup(tmp_path, monkeypatch)
    calls = []

    def fit(spec, contract, train, budget):
        assert spec == {"equation": "y"}
        assert budget["starts"] == 2
        calls.append(budget["seed"])
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        if budget["seed"] == 41:
            return {"choice": None, "initial": {"reasons": ["failed check"]}}
        return original

    monkeypatch.setattr(check.study, "_compute", fit)
    with pytest.raises(RuntimeError, match="interrupted"):
        check.run(*args)
    summary = check.run(*args)
    assert summary["choices"] == {"parent": 2, "rejected": 1}
    assert summary["rows"][1]["reasons"] == ["failed check"]
    assert summary == check.run(*args)
    assert calls == [40, 41, 41, 42]
    monkeypatch.setattr(check, "_code", lambda: {"version": 2})
    with pytest.raises(ValueError, match="frozen artifact"):
        check.run(*args)


def test_abort_on_failed_replication(tmp_path, monkeypatch):
    args, original = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(check.study, "_compute", lambda *a: original | {"choice": None})
    with pytest.raises(ValueError, match="Control fit"):
        check.run(*args)
    assert not (args[0] / "fits/41.json").exists()
    assert not (args[0] / "summary.json").exists()


def test_abort_on_different_parent_or_data(tmp_path, monkeypatch):
    args, _ = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(
        check.study.search, "generate", lambda *a: {"shortlist": [{}, {"spec": {}}]}
    )
    with pytest.raises(ValueError, match="Regenerated parent"):
        check.run(*args)
    (tmp_path / "public/proposer_prompt.txt").write_text("different")
    with pytest.raises(ValueError, match="Training inputs"):
        check.run(*args)
    with pytest.raises(ValueError, match="independent output"):
        check.run(args[1], *args[1:])


def test_response_report_keeps_all_pairs():
    pairs = [{"predicted": 1.1}, {"predicted": 0.8}]
    raw = {
        "initial": {"reasons": []},
        "finding": {"driver": "u", "target": "q"},
        "choice": "filtered",
        "attempts": {
            "filtered": {
                "audit": {
                    "nmse": 0.1,
                    "targets": {"q": {"pairs": pairs}},
                    "reasons": [],
                }
            }
        },
    }
    row = check._describe(4, raw)
    assert (
        row["pairs"] == pairs and row["target"] == "q" and row["training_nmse"] == 0.1
    )
