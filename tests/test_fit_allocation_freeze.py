"""Require complete independently signed forecasts before scoring begins."""

import pytest

from scripts.fit_allocation import freeze, issue, outcomes, study
from scripts.formal_evaluation import identity as ids


def test_incomplete_panels_cannot_be_scored(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "enrollment", lambda root: {"first": "a", "second": "b"})
    with pytest.raises(ValueError, match="exactly"):
        freeze.collect(tmp_path, {"first": "abc"})
    with pytest.raises(ValueError, match="Unknown experiment"):
        freeze.paths(tmp_path, "alien")
    key = ids.write(tmp_path / "first/verified.json", {"design": "b"})[ids.DIGEST]
    with pytest.raises(ValueError, match="Wrong panel"):
        freeze.run(tmp_path, "first", key)
    with pytest.raises((ValueError, OSError)):
        outcomes.run(tmp_path, "abc")


def test_seal_rechecks_controls_with_no_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "enrollment", lambda root: {"batch": "a"})
    sample, dst = freeze.paths(tmp_path, "batch")

    def write(path, **value):
        return ids.write(path.with_suffix(".json"), value)[ids.DIGEST]

    tag = write(sample / "verified", states={"pin": "1"}, forms={"pin": "2"})
    ref = write(sample / "decisions", states="1", forms="2")
    monkeypatch.setattr(
        study, "checked", lambda *a: ({"reference": ref}, {"cases": {"k": {}}})
    )
    monkeypatch.setattr(
        issue, "verify", lambda *a: {"cases": {"k": {}}, "allocation": "A"}
    )
    control = write(dst / "standalone/k", value=1)
    cold = write(dst / "standalone", allocation="A", cases={"k": control})
    switch = write(dst / "stopping/k", value=1)
    forecasts = dst / "stopping/k.npz"
    forecasts.write_bytes(b"stable")
    stop = write(
        dst / "stopping",
        allocation="A",
        cases={"k": {"selection": switch, "forecasts": ids.sha(forecasts)}},
    )
    seal = write(
        dst / "lock",
        method=freeze.METHOD,
        label="batch",
        design="a",
        verified=tag,
        reference=ref,
        allocation="A",
        issued="ok",
        standalone=cold,
        stopping=stop,
    )
    group = freeze.collect(tmp_path, {"batch": seal})[ids.DIGEST]
    assert freeze.verify(tmp_path, group)["batch"]["label"] == "batch"
    with pytest.raises(ValueError):
        freeze.verify(tmp_path, "0" * 64)
    forecasts.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="Different stopping forecast"):
        outcomes.run(tmp_path, group)
