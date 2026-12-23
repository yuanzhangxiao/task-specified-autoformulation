"""Synthetic test envelopes only. The official arrays never enter pytest."""

import json
from pathlib import Path

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.official_test import audit, custody, equations
from scripts.orion_freeze_audit import digest
from tests.test_orion_validation_audit import TAG, make_inputs, put, seal, synthetic


def _read(path):
    doc = json.loads(path.read_bytes())
    doc.pop(ids.DIGEST)
    return doc


def _toy(root: Path) -> tuple[dict, str]:
    """Build three artificial pulse experiments with one fallback."""
    _, rows = make_inputs(root.parent / "data")
    mock = synthetic(root)
    intake = root / "intake"
    results = root / "results"
    pins = {
        "split": "test",
        "panels": 1,
        "variants": 1,
        "events": 3,
        "histories": 6,
        "scored_samples": 18,
        "failures": 0,
        "fallbacks": 1,
        "method": mock["method"],
    }
    path = intake / "public/requests.json"
    pins["request"] = put(path, seal(_read(path) | {"split": "test"}))
    for key, path in [
        ("predictions", root / "issued/predictions.json"),
        ("outcomes", intake / "private/outcomes.json"),
    ]:
        pins[key] = put(path, seal(_read(path) | {"request": pins["request"]}))
    body = {
        k: pins[k] for k in ("split", "method", "request", "predictions", "outcomes")
    }
    score_plan = put(results / "plan.json", seal(body))
    path = results / TAG / "scores.json"
    scores = {"instrument": put(path, seal(_read(path) | {"plan": score_plan}))}
    path = results / "summary.json"
    summary = put(
        path,
        seal(_read(path) | {"split": "test", "plan": score_plan, "scores": scores}),
    )
    pins["plan"] = put(intake / "plan.json", seal({"purpose": "toy"}))
    put(intake / "private/source/instrument.json", seal({"rows": rows}))
    pins["intake"] = put(
        intake / "commitments.json",
        seal(
            {
                "plan": pins["plan"],
                "files": custody._inventory(intake / "private"),
                "request": pins["request"],
                "outcomes": pins["outcomes"],
            }
        ),
    )
    return pins, summary


def test_reconstruct_and_resume(tmp_path, monkeypatch):
    root = tmp_path / "sample"
    pins, summary = _toy(root)
    monkeypatch.setattr(audit, "registered", lambda: pins)
    args = root, root / "training", root / "audit", summary
    result = audit.audit(*args)
    assert result == audit.audit(*args)
    assert result["summary"]["fallbacks"] == 1
    assert result["summary"]["mean"] == pytest.approx(17 / 12)
    assert result["qualifications"]["pair_outputs"] == 4
    assert result["scored_samples"] == 18
    path = root / "results" / TAG / "scores.json"
    body = _read(path)
    body["value"]["summary"]["mean"] = 0
    put(path, seal(body))
    with pytest.raises(ValueError, match="Commitment mismatch"):
        audit.audit(*args)


def test_require_all_forecasts_before_private_access(tmp_path, monkeypatch):
    root = tmp_path / "sample"
    pins, summary = _toy(root)
    monkeypatch.setattr(audit, "registered", lambda: pins)
    monkeypatch.setattr(audit, "_observations", lambda *_: pytest.fail("read answers"))
    path = root / "issued/predictions.json"
    body = _read(path)
    body["predictions"][TAG].pop()
    pins["predictions"] = put(path, seal(body))
    with pytest.raises(ValueError, match="Incomplete forecasts"):
        audit.audit(root, root / "training", root / "audit", summary)


def test_check_source_slots_even_when_newly_sealed(tmp_path, monkeypatch):
    root = tmp_path / "sample"
    pins, summary = _toy(root)
    monkeypatch.setattr(audit, "registered", lambda: pins)
    path = root / "intake/private/source/instrument.json"
    obj = _read(path)
    obj["rows"].reverse()
    put(path, seal(obj))
    receipt = root / "intake/commitments.json"
    pins["intake"] = put(
        receipt,
        seal(_read(receipt) | {"files": custody._inventory(root / "intake/private")}),
    )
    with pytest.raises(ValueError, match="Commitment mismatch"):
        audit.audit(root, root / "training", root / "audit", summary)


def test_denominator_and_external_digest(tmp_path, monkeypatch):
    root = tmp_path / "sample"
    pins, summary = _toy(root)
    monkeypatch.setattr(audit, "registered", lambda: pins)
    pins["scored_samples"] += pins["histories"]
    with pytest.raises(ValueError, match="denominator"):
        audit.audit(root, root / "training", root / "audit", summary)
    pins["scored_samples"] = 18
    with pytest.raises(ValueError, match="Commitment mismatch"):
        audit.audit(root, root / "training", root / "audit", digest("other"))
    with pytest.raises(ValueError, match="separate"):
        audit.audit(root, root / "training", root / "results", summary)


def test_registration_is_external(tmp_path, monkeypatch):
    pins = equations.registered()
    p = tmp_path / "changed.json"
    p.write_text(json.dumps(pins | {"variants": pins["variants"] + 1}))
    monkeypatch.setattr(equations, "PINS", p)
    with pytest.raises(ValueError, match="pre-score"):
        equations.registered()
    monkeypatch.setattr(equations, "FORECAST", ids.sha(p))
    with pytest.raises(ValueError, match="disagree"):
        equations.registered()
