from dataclasses import replace

import numpy as np
import pytest

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import fit, modes, operators, profile
from scripts.transfer_hybrid.records import Sample, Training


def fixture():
    x = np.random.default_rng(6).normal(size=(8, 48, 1))
    y = 1.5 + 1.23 * modes.mode(np.abs(x[..., 0]), "lag", 0.43)
    return Training(
        Sample(x, y), np.zeros(8, dtype=int), "Unrecognized laboratory task", 0.14
    )


def nominations():
    state = {"driver": "x1", "mode": "lag", "sign": "positive", "doubling": "twice"}
    return fit.Proposal([state], {"h1": ["abs(X)", "exp(__builtins__)"]})


def test_new_function_must_win_a_slot_and_the_internal_reserve(tmp_path):
    data = fixture()
    engine = fit.Engine(data)
    llm = nominations()
    deterministic = engine.search()
    first = engine.search(fit.Proposal(llm.states, {}))
    second = engine.search(llm)
    assert second["operators"][1]["status"] == "rejected"
    for value in deterministic, first, second:
        assert value["arms_cost"]["slots"] == 24
        assert 0 < value["arms_cost"]["calls"] <= 24 * 24
        assert value["graph"]["cost"] == value["pick"]["cost"]
        assert value["pick"]["branch"] in value["near"]
        ids.write(tmp_path / "test" / (ids.content_hash(value) + ".json"), value)
    assert all(v["fits"][:4] == deterministic["fits"][:4] for v in (first, second))
    assert second["pick"]["terms"][0]["op"] == "abs(X)"
    assert second["predictions"][0]["native_match"] is None
    assert second["predictions"][0]["claims"][0]["match"]
    assert second["training"] < 0.0001 < deterministic["training"]
    changed = fit.Engine(
        replace(data, description="A different description", dt=0.0003)
    )
    assert changed.search(llm) == second
    assert engine.search(fit.Proposal([], {})) == deterministic
    # New commands are allowed to carry zero excitation.
    v, bad = fit.predict(second, np.zeros_like(data.full.x))
    assert not bad
    np.testing.assert_allclose(v, second["refit"][0])


def test_shift_rescaling_and_domain_limits():
    assert operators.equivalent("sigmoid(A*X)", "tanh(A*X)")
    assert operators.native_at("3*sin(1.324*X)+5", 1) == "sin(A*X)"
    assert not operators.equivalent("1/(X*0)", "X")
    assert operators.native_at("X/(1+A*X^2)", 0.3) is None
    # Finite on calibration, invalid on later commands. Substitute training mean.
    t = modes.Term("x1", "lag", "sqrt(49-X^2)")
    value = fit.Hypothesis((t,), (3.0, 1.0), (1,), 0.1, 0.1, 1)
    fake = {
        "pick": value.record(),
        "refit": value.gains,
        "scale": [1.0],
        "constant": 42.0,
    }
    pred, bad = fit.predict(fake, np.full((2, 14, 1), 9.0))
    assert bad and (pred == 42.0).all()
    x = np.zeros((2, 14, 1))
    x[1, 6:] = 9.0
    extended, issues = fit.rollout(fake, x)
    assert issues == [{"event": 1, "first_bad": 6}]
    assert (
        (extended[0] == 3).all()
        and (extended[1, :6] == 3).all()
        and (extended[1, 6:] == 42).all()
    )


def test_paid_prefix_preserves_evidence(monkeypatch):
    engine = fit.Engine(fixture())
    with pytest.raises(ValueError, match="existing profile"):
        engine.search(limit=1)
    result = engine.search()

    def fail(*a, **kw):
        raise AssertionError("charged twice")

    monkeypatch.setattr(profile.Projection, "solve", fail)
    assert engine.search(limit=result["arms_cost"]["calls"]) == result
    cutoff = result["fits"][0]["calls"] + 1
    censored = engine.search(limit=cutoff)
    assert censored["arms_cost"]["calls"] == cutoff
    assert censored["fits"][:1] == result["fits"][:1] and len(censored["fits"]) == 2
    assert censored["fits"][1]["calls"] == 1
    assert engine.search(limit=0)["pick"]["branch"] == 0
    with pytest.raises(ValueError, match="exceeds"):
        engine.search(limit=600)


def test_simple_tie_and_no_signal():
    cheap = fit.Hypothesis((), (1.0,), (), 1.0, 0.102, 0)
    costly = fit.Hypothesis(
        (modes.Term("x1", "adapt"),), (1.0, 4.0), (0,), 0.05, 0.10, 1
    )
    assert fit.best_list([costly, cheap]) == [cheap, costly]
    assert fit.best_list([costly, replace(cheap, selection=0.106)]) == [costly]
    v = fixture()
    fit_data = replace(v, full=Sample(np.zeros_like(v.full.x), v.full.y))
    assert fit.Engine(fit_data).search()["pick"]["branch"] == 0
    with pytest.raises(ValueError, match="Undefined"):
        fit.Engine(replace(v, full=Sample(v.full.x, np.ones_like(v.full.y))))
