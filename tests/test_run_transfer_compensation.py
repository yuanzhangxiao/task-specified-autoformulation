"""Standalone recovery reader, checkpoint replay and training-only launcher."""

from types import SimpleNamespace

import pytest

from autoformalism import research
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_transfer_compensation as cli


def _campaign(tmp_path, monkeypatch, fault=None):
    paths = {
        name: tmp_path / name
        for name in ("source", "revisions", "archive", "recovery", "root")
    }
    old = paths["recovery"]
    flags = {"training_only": True, "promoted": False}
    env = {"src": "earlier", "scripts": "launcher", "runtime": "fixed"}
    original = flags | {"environment": env, "protocol": "prior"}
    plan = sealed_write(old / "plan.json", original)["artifact_sha256"]
    current = original | {"environment": env | {"src": "new"}}
    if fault == "script":
        current["environment"]["scripts"] = "different"
    monkeypatch.setattr(cli.upstream, "_load", lambda *args: (current, ["record"]))
    args = ({"contract": 1}, ["train_000"], {"a": "source"})
    monkeypatch.setattr(cli.upstream, "_groups", lambda entries: {"g": args})
    branch = {"fit": "prior"}
    pool = flags | {"branches": [{"checkpoint": "branch"}]}
    for name, result in [("pool", flags), ("branch", branch)]:
        if name == fault:
            continue
        pin = content_hash([plan, "g", name])
        if fault == "pin-" + name:
            pin = "wrong"
        sealed_write(old / "g" / f"{name}.json", {"upstream": pin, "result": result})
    sealed_write(
        old / "summary.json",
        flags
        | {
            "screened": 1,
            "groups": {"g": {} if fault == "summary" else pool},
            "plan": plan,
        },
    )

    def replay(*received, checkpoint):
        assert received == args

        def refuse():
            pytest.fail("Attempted to recompute a historical fit")

        assert checkpoint("pool", refuse) == flags
        assert checkpoint("branch", refuse) == branch
        return pool

    calls = []

    def review(*received, checkpoint):
        assert received == (*args, pool, {"branch": branch})

        def fit():
            calls.append("fit")
            return {"family": "f", "status": "checked", "trials": []}

        return flags | {
            "protocol": "new",
            "promoted": fault == "promoted",
            "reviews": [checkpoint("trial", fit)],
        }

    monkeypatch.setattr(cli.transfer_recovery, "run", replay)
    monkeypatch.setattr(
        research,
        "transfer_compensation",
        SimpleNamespace(PROTOCOL="new", run=review),
        raising=False,
    )
    return paths, calls


def test_replay_preserves_history_and_resumes_new_fits(tmp_path, monkeypatch):
    paths, calls = _campaign(tmp_path, monkeypatch)
    result = cli.run(**paths)
    assert result == cli.run(**paths)
    assert calls == ["fit"]
    assert result["training_only"] and not result["promoted"]
    assert result["groups"]["g"]["reviews"][0]["family"] == "f"
    with pytest.raises(ValueError, match="Separate"):
        cli.run(**(paths | {"root": paths["recovery"] / "nested"}))


@pytest.mark.parametrize(
    "fault", ["pool", "branch", "pin-pool", "pin-branch", "summary", "script"]
)
def test_bad_history_fails_before_new_optimization(tmp_path, monkeypatch, fault):
    paths, calls = _campaign(tmp_path, monkeypatch, fault)
    with pytest.raises(
        FileNotFoundError if fault in ("pool", "branch") else ValueError
    ):
        cli.run(**paths)
    assert calls == []
    assert not (paths["root"] / "summary.json").exists()


def test_rejects_promoted_results(tmp_path, monkeypatch):
    paths, _ = _campaign(tmp_path, monkeypatch, "promoted")
    with pytest.raises(ValueError, match="Invalid compensation"):
        cli.run(**paths)
