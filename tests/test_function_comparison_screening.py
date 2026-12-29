"""The common graph and invitation should precede all new language turns."""

from dataclasses import replace

import pytest

from scripts.discovery_llm import protocol as p
from scripts.function_comparison import screening
from tests.test_function_revision_policy import prepared


def test_equal_invitations_and_refusal_to_use_substituted_parent(tmp_path):
    data, original = prepared(lambda x: x**5)
    a = screening.Ancestor(data, original, {"covered": True}, "x" * 64, "trial")
    home = tmp_path / "cases" / "sample"
    view = screening.prepare(a, home, broaden=True)
    seal, r = view.seal(tmp_path / "transfer")
    assert r["tier"] == "standard" and len(r["jobs"]) == 9
    assert set(r["controls"]) == {"ancestor", "library", "broad_library"}
    summary = screening.bundle(tmp_path, {"sample": seal})
    assert summary["requests"] == 9
    check = screening.prepare(a, home, broaden=True, verify=True)
    assert check.seal(tmp_path / "transfer")[0] == seal
    assert screening.bundle(tmp_path, {"sample": seal}, verify=True) == summary
    with pytest.raises(ValueError):
        screening.prepare(replace(a, pin="x"), home, broaden=True)
    tag = next(iter(r["jobs"].values()))
    (tmp_path / "transfer/jobs" / (tag + ".json")).write_text("{}")
    with pytest.raises(ValueError):
        check.seal(tmp_path / "transfer")


def test_no_primary_is_an_explicit_control(tmp_path):
    data, _ = prepared(lambda x: x * 0)
    language = {"profile": p.profile("gemma-4-31b-it", 1)}
    a = screening.Ancestor(
        data, None, {"covered": False, "language": language}, "x" * 64, "trial"
    )
    view = screening.prepare(a, tmp_path / "cases" / "sample", broaden=False)
    seal, r = view.seal(tmp_path / "transfer")
    assert not r["jobs"] and len(r["profiles"]) == 1
    assert r["gate"]["reason"] == "no_primary_fit"
    assert screening.bundle(tmp_path, {"sample": seal})["bundle"] is None
    with pytest.raises(ValueError):
        screening.prepare(a, tmp_path / "other", broaden=True)
    with pytest.raises(ValueError):
        screening.bundle(tmp_path, {})


def test_from_packet_uses_portable_name(tmp_path, monkeypatch):
    data, _ = prepared(lambda x: x * 0)
    base = {
        "covered": data.context.program.covered,
        "inputs": data.identity,
        "primary": None,
    }
    monkeypatch.setattr(screening.inputs, "load", lambda *args: data)
    monkeypatch.setattr(screening.forecast, "model", lambda *args: (data.data, base))
    view = screening.Ancestor.load(
        tmp_path / "packet_demo", tmp_path / "request", tmp_path / "base", "tag"
    )
    assert view.packet == "packet_demo"
    assert screening.prepare(view, tmp_path / "out", broaden=True).tier == "closed"
