"""Charge nominations under the fixed allowance and verify resumed fitting."""

import json

import pytest

from scripts.model_discovery import fit, inputs
from tests.test_model_discovery_inputs import fresh


def test_fit_checkpoint_and_duplicate_accounting(tmp_path, monkeypatch):
    p, r, d = fresh(tmp_path)
    q = inputs.load(p, r)
    original = fit.construct.nominate_all(q)
    a = original["slots"]["r00"]
    b = original["slots"]["r01"]
    monkeypatch.setattr(
        fit.construct, "nominate_all", lambda _: {"slots": {"a": a, "b": b, "c": a}}
    )
    with pytest.raises(ValueError, match="No completed"):
        fit.start(q, p, r, d, verify=True)
    calls = []
    inner = fit.solver.evaluate

    def tracked(*args):
        calls.append(args[-1])
        return inner(*args)

    monkeypatch.setattr(fit.solver, "evaluate", tracked)
    pool = fit.start(q, p, r, d)
    assert pool["charged"] == 3 and pool["computed"] == len(calls) == 2
    assert pool["costs"]["a"] == pool["costs"]["c"]
    assert fit.start(q, p, r, d, verify=True) == fit.start(q, p, r, d) == pool
    assert len(calls) == 2
    cache = list((d / "receipts").glob("*.json"))
    cache[0].unlink()
    with pytest.raises(ValueError, match="Missing numerical"):
        fit.start(q, p, r, d, verify=True)
    assert fit.start(q, p, r, d) == pool
    assert len(calls) == 3
    v = json.loads(cache[0].read_text())
    v["option"]["start"] = 99
    cache[0].write_text(json.dumps(v))
    with pytest.raises(ValueError, match="digest"):
        fit.start(q, p, r, d)
    with pytest.raises(ValueError, match="outside"):
        fit.start(q, p, r, p / "output")
