"""Deployment parity uses the complete public roster and authenticated decisions."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.mechanism_integration import prepare, registry, reverse


def test_independent_reverse_freeze(tmp_path, monkeypatch):
    folder = tmp_path / "training"
    folder.mkdir()
    (tmp_path / "development").mkdir()
    entries = {k: {"system": k, "files": {"data": k}} for k in ("x", "y")}
    (tmp_path / "intake.json").write_text(json.dumps({"packets": entries}))
    cases = {m: {k: m + k for k in entries} for m in prepare.CONDITIONS}
    roster = {
        k: {
            "system": k,
            "prompt": "ask" + k,
            "conditions": {
                m: {"training": entries[k]["files"]} for m in prepare.CONDITIONS
            },
        }
        for k in entries
    }
    pin = ids.write(
        folder / "lock.json",
        {
            "manifest": "digest",
            "cases": cases,
            "coordinator": ids.sha(Path(reverse.pools.__file__)),
        },
    )[ids.DIGEST]
    monkeypatch.setattr(prepare, "roster", lambda *_: roster)
    monkeypatch.setattr(prepare, "paths", lambda root, k, m: (k, m))
    monkeypatch.setattr(registry, "runtime", lambda: "unchanged")
    calls = []

    def get(k, path, tag):
        calls.append(tag)
        return SimpleNamespace(data=SimpleNamespace(info={"sd": {k: 1.0}})), {
            "inputs": {"training": {"data": k}},
            ids.DIGEST: tag,
            "charged": 0,
            "strategies": {},
            "primary": None,
        }

    monkeypatch.setattr(reverse.forecast, "model", get)
    monkeypatch.setattr(
        reverse.inputs, "fingerprint", lambda k, m: {"training": {"data": k}}
    )
    verify = registry.freeze(tmp_path, pin, tmp_path)
    first = list(calls)
    calls.clear()
    assert reverse.rebuild(tmp_path, verify, tmp_path)
    assert calls == first[::-1]
    entries["x"]["files"]["data"] = "different"
    (tmp_path / "intake.json").write_text(json.dumps({"packets": entries}))
    with pytest.raises(ValueError, match="source"):
        reverse.rebuild(tmp_path, verify, tmp_path)
