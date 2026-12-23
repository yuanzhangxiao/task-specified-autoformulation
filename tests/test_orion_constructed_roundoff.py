"""Use synthetic fixtures only. Never alter a frozen study or evaluate its data."""

import math

import pytest

from scripts import orion_constructed_roundoff as intake
from scripts.orion_assessment import records as io
from scripts.orion_constructed import design, generate, release, score


def sample(p):
    return {"keep": ["N", "C", "H"], "reason": "fixed", "prob": p}


def test_changes_validation_only():
    prob = [1 + intake.TOLERANCE, 0.0, 0.0]
    entries = {"a": {"x": sample(prob), "y": sample(None)}}
    index = {"x": "", "y": ""}
    raw = io.encode({"methods": entries})
    with pytest.raises(ValueError, match="probability"):
        score.methods(raw, index)
    original, changes = intake.validate(raw, index)
    assert changes == {"a": {"x": intake.TOLERANCE}}
    assert original == entries
    assert raw == io.encode({"methods": original})


@pytest.mark.parametrize(
    "p",
    [
        [1 + 129 * math.ulp(1.0), 0, 0],
        [1 + 1e-15, -1e-15, 0],
        [1 + 1e-15, 1e-10, 0],
        [1 + 1e-15, 0, True],
        [1 + 1e-15, 0],
        [0.5, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
)
def test_refuse_broader_changes_or_no_need(p):
    with pytest.raises(ValueError):
        intake.validate(io.encode({"methods": {"a": {"x": sample(p)}}}), {"x": ""})


def test_preflight_before_unblinding_and_brier_uses_original(tmp_path, monkeypatch):
    d = design.designs()[0]
    monkeypatch.setattr(design, "designs", lambda: [d])
    root = tmp_path / "fixture"
    protocol = generate.prepare(root)["protocol"]
    generate.publish(root, protocol)
    bank = tmp_path / "bank"
    sha = io.save(bank, b"test")
    release.release(root, protocol, bank, sha)
    trial = tmp_path / "submitted"
    n = d["members"][0]["name"]
    entry = sample([0, 1 + 16 * math.ulp(1.0), 0])
    digest = io.save(trial, io.encode({"methods": {"demo": {n: entry}}}))
    args = (root, protocol, sha, trial, digest)
    previous = io.read

    def inspect(path, expected=None):
        if path.name == "truth.json":
            assert (
                root / "private" / "submission.json"
            ).read_bytes() == trial.read_bytes()
            assert (
                previous(root / "private" / "decision-lock.json")["submission"]
                == digest
            )
        return previous(path, expected)

    monkeypatch.setattr(io, "read", inspect)
    with pytest.raises(ValueError, match="Different validation"):
        intake.run(*args, "wrong")
    pre = intake.run(*args, None)
    assert pre["counts"] == {"demo": 1}
    assert not (root / "private" / "decision-lock.json").exists()
    assert not (root / "scored" / "summary.json").exists()
    assert intake.run(*args, None) == pre
    result = intake.run(*args, pre["validation"])
    report = io.read(root / "scored" / "summary.json", result["digest"])
    assert result == intake.run(*args, pre["validation"])
    assert report["methods"]["demo"]["all"]["brier_issued"] == 1 + entry["prob"][1] ** 2
    assert report["methods"]["demo"]["all"]["brier_issued"] > 2
    assert (root / "private" / "submission.json").read_bytes() == trial.read_bytes()
    changed = tmp_path / "other"
    different = io.save(changed, trial.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Different validation"):
        intake.run(root, protocol, sha, changed, different, pre["validation"])
