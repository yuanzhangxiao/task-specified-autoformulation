"""Joint refit receipts and declared neighborhoods stay separate."""

from copy import deepcopy
from math import inf

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import nonlinear_cases as audit
from tests.test_candidate_fitting import _case


def _fixture():
    contract, spec, train = _case()
    spec["formula"]["parameters"]["b"] = 0
    variant = {"id": "sample", "truth": [False], "spec": spec}
    receipt = {
        "diagnostics": {"free": 2, "optimization_substeps": 8},
        "calls": 17,
        "before_nmse": 1.0,
        "after_nmse": 0.2,
        "status": "unresolved",
        "spec": None,
    }
    return variant, receipt, contract, train


def test_fine_grid_fixed_zero_signal_and_unreleased_improvement():
    variant = audit._variant(*_fixture(), 4, 20)
    assert variant["substeps"] == 8
    assert variant["free"] == ["a", "b"]
    assert variant["after"] == variant["before"] == 1.0
    box = audit.local_box(variant, 0.25)
    assert box["a"] == pytest.approx((0.225, 0.375))
    assert box["b"] == pytest.approx((-0.0025, 0.0025))
    assert box["c"] == (0.4, 0.4)
    assert audit.local_box(variant, 0)["a"] == (0.3, 0.3)
    for value in (-0.1, True, inf, float("nan")):
        with pytest.raises(ValueError, match="radius"):
            audit.local_box(variant, value)
    with pytest.raises(ValueError, match="declaration"):
        audit.local_box(variant | {"free": ["d"]}, 1)


def test_recovery_cannot_enlarge_box_or_change_fixed_coefficients():
    v, r, c, rows = _fixture()
    initial = audit._variant(v, r, c, rows, 4, 20)
    r.update(status="partial", spec=deepcopy(v["spec"]))
    params = r["spec"]["formula"]["parameters"]
    params["a"] = 1000.0
    improved = audit._variant(v, r, c, rows, 4, 20)
    assert improved["after"] == 0.2 and improved["recovered"]["a"] == 1000
    assert audit.local_box(initial, 0.2) == audit.local_box(improved, 0.2)
    params["c"] = 1
    with pytest.raises(ValueError, match="retained"):
        audit._variant(v, r, c, rows, 4, 20)
    with pytest.raises(ValueError, match="protocol"):
        audit._variant(v, r, c, rows, 2, 20)
    rows[-1]["trajectory_id"] = "val_0"
    with pytest.raises(ValueError, match="train"):
        audit._variant(v, r, c, rows, 4, 20)


def test_sealed_training_only_load_preserves_abstentions(tmp_path, monkeypatch):
    """Deliberately supply no assessment archive."""
    v, r, contract, rows = _fixture()
    source = tmp_path / "source"
    label, declined = "sample/fold-1", "sample/fold-2"
    ids = [e["trajectory_id"] for e in rows]
    inputs = {"events": ids, "omitted": ["train_9"], "fold_sha256": content_hash(rows)}
    model = {
        "contract": contract,
        "fit": {"rk4_substeps": 4, "scales": {"y": 2.0}},
        "artifact_sha256": "warm",
    }
    names = ["start"]
    cases = {
        label: {
            "roots": [{"names": names, "model": model}],
            "inputs": inputs,
            "reason": None,
        },
        declined: {"roots": [], "reason": "abstention"},
    }
    fits = tmp_path / "fits"
    plan = sealed_write(
        fits / "plan.json",
        {"inputs": content_hash(cases), "training_only": True, "calls": 20},
    )
    path = fits / label / "0/pool.json"
    bank = sealed_write(
        path,
        {
            "plan": plan["artifact_sha256"],
            "model": "warm",
            "label": label,
            "names": names,
            "bank": {"variants": [v]},
            "recovery": [r],
        },
    )
    choices = {label: [bank["artifact_sha256"]], declined: []}
    lock = sealed_write(
        fits / "locked.json", {"plan": plan["artifact_sha256"], "choices": choices}
    )
    sealed_write(source / label / "coverage.json", {"screen": {}})
    monkeypatch.setattr(audit, "FITS", lock["artifact_sha256"])
    monkeypatch.setattr(audit.recovery_census, "inventory", lambda *_: cases)
    monkeypatch.setattr(audit.matched_locks, "_input", lambda *_: (contract, rows))
    args = tmp_path, source, source, source
    data = audit.load(*args)
    assert data[label]["rows"] == rows and data[label]["scales"] == {"y": 2.0}
    assert data[label]["variants"][0]["calls"] == 17
    assert data[declined]["variants"] == [] and not data[declined]["rows"]
    assert data == audit.load(*args)
    path.write_text(path.read_text().replace("warm", "cold"))
    with pytest.raises(ValueError, match="digest"):
        audit.load(*args)
