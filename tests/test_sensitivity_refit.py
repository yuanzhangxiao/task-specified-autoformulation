"""Training-only integration controls for conditional block selection."""

from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import protected_response as pr
from scripts import run_equation_sensitivity as runner
from scripts import sensitivity_refit as probe
from tests.test_run_coupled_refits import _evidence, _feedback
from tests.test_run_coupled_refits import system as system

__all__ = ["system"]


def _latent(p):
    spec = p["spec"]
    graph = spec["graph"]
    graph["sources"].update(buffer=["v"], y=["d", "u", "z", "buffer"])
    graph["variable_types"]["buffer"] = "differential"
    graph["initializers"]["buffer"] = {"mode": "value", "scope": "shared_training"}
    formula = spec["formula"]
    formula["initializers"]["buffer"] = "zero"
    formula["parameters"].update(zero=0.0, c=0.2)
    formula["equations"].update(buffer="c*v", y="a*d+b*u+buffer+h*max(0,z-4)")
    row = p["train"][0]
    row["inputs"]["v"] = [1.0] * 4
    row["targets"]["y"] = [3.0, 4.825, 7.05, 9.05]
    engine = pr._engine(p["contract"], spec, p["train"], 3, 8)
    params = formula["parameters"]
    report = pr.release._check(engine, params)
    curves = engine.replay({"parameters": params})[1]["curves"]
    return p | {
        "fit": report["fit"],
        "report": report,
        "original": report,
        "restricted": report,
        "curves": curves,
    }


def test_identifies_hidden_dynamics_and_recovers_gain(system, tmp_path, monkeypatch):
    packet = _latent(system)
    evidence = _evidence(packet)
    s = probe.screen(packet, packet, evidence, _feedback())
    assert s["focus"] == "y"
    assert s["status"] == "nominated" and s["chosen"]["add"] == [["buffer"]]
    assert "zero" not in s["chosen"]["keys"]
    assert len(probe.arms(s)) == 2
    args = (
        tmp_path,
        "abc",
        packet,
        packet,
        evidence,
        s["focus"],
        "fit",
        s["chosen"]["keys"],
        100,
    )
    shots = [probe.solve((*args, i)) for i in (0, 1)]
    review = probe.inspect((*args, shots))
    assert review["agreement"]
    for r in review["attempts"]:
        assert r["shot"]["parameters"]["c"] == pytest.approx(0.4, abs=0.002)
        assert r["score"] < 1e-7
        assert not r["violations"]
    monkeypatch.setattr(
        probe.solver, "optimize", lambda *_: pytest.fail("repeated search")
    )
    assert probe.solve((*args, 0)) == shots[0]
    assert probe.inspect((*args, shots)) == review
    with pytest.raises(ValueError, match="identity"):
        probe.solve((tmp_path, "other", *args[2:], 0))


def test_advice_withheld_and_derivative_failure_abstain(system, monkeypatch):
    ev = _evidence(system)
    assert probe.screen(system, system, ev, {})["status"] == "withheld"
    monkeypatch.setattr(probe, "directional_gap", lambda *_: [1.0, 1.0, 1.0, 0.0])
    r = probe.screen(system, system, ev, _feedback())
    assert r["status"] == "withheld" and probe.arms(r) == {}


def test_kink_and_bound_aware_directional_checks():
    search = SimpleNamespace(names=["k"], lo=np.array([0.0]), hi=np.array([1.0]))

    def evaluate(x):
        assert x[0] >= 0
        return [np.array([[[x[0]]]])]

    search.evaluate = evaluate
    errors = np.array([[[0.0, 1.0]]])
    assert max(probe.directional_gap(search, errors)) == 0
    search.lo[:] = -1.0
    search.evaluate = lambda x: evaluate(abs(x))
    assert min(probe.directional_gap(search, errors)) > 0.5
    search.evaluate = lambda x: (_ for _ in ()).throw(ArithmeticError())
    assert probe.directional_gap(search, errors) is None


def test_do_not_infer_necessity_from_unconfirmed_subset():
    trials = [{"add": a} for a in ([], [["a"]], [["b"]], [["a"], ["b"]])]
    study = {
        "status": "nominated",
        "trials": trials,
        "chosen": trials[-1],
        "threshold": 1e-4,
        "loss": 2.0,
    }
    records = {k: {"scores": [1.0, 1.0], "agreement": True} for k in probe.arms(study)}
    assert probe.interpret(study, records)["status"] == "no_confirmed_gain"
    records["arm-3"]["scores"] = [0.96, 0.97]
    assert probe.interpret(study, records)["status"] == "gain_over_all_tested_subsets"
    records["arm-1"]["scores"] = [0.96, 0.97]
    assert probe.interpret(study, records)["status"] == "gain_over_base_only"
    records["arm-1"]["agreement"] = False
    assert (
        probe.interpret(study, records)["status"] == "gain_over_base_subset_unresolved"
    )
    records["arm-3"]["agreement"] = False
    assert probe.interpret(study, records)["status"] == "refit_unresolved"
    del records["arm-3"]
    with pytest.raises(ValueError, match="Incomplete"):
        probe.interpret(study, records)


def test_lock_even_for_excluded_labels(tmp_path, monkeypatch):
    args = Namespace(feedback=tmp_path, source=tmp_path, workers=1, budget=30)
    monkeypatch.setattr(
        runner.previous.load_feedback_fit,
        "_index",
        lambda _: (None, {"choices": {"system/full": "correct"}}),
    )
    sealed_write(
        tmp_path / "coverage.json",
        {
            "training_only": True,
            "changes_decisions": False,
            "rows": [
                {"label": "system/full", "choice_sha256": "stale", "status": "abstain"}
            ],
        },
    )
    with pytest.raises(ValueError, match="Coverage differs"):
        runner.run(args)


def test_late_and_paired_guards_match_independent_replay(system):
    from scripts import confirm_selective_metrics as extra

    p = _latent(system)
    ev = _evidence(p)
    r = probe.screen(p, p, ev, _feedback())
    assert extra.rescreen(p, p, ev, r)["metrics"] == r["metrics"]
    keys = r["chosen"]["keys"]
    search = extra.Protected(p, p, ev, keys, r["focus"], 100)
    pair = runner.previous.review.matched(ev, ev["selection"])["pair"]
    e = search.e
    metrics = runner.previous.coupled_metrics.assess(
        p["train"], p["curves"], e.scales, pair
    )
    window = search.now.compare(p["curves"])["window_rmse"]
    assert search.anchor == pytest.approx(
        extra.measured(metrics, window, ev["selection"]["target"], e.scales)
    )
    z = np.zeros(len(keys))
    errors = search.evaluate(z, True)[0]
    tangent = search.extra_losses(errors)
    delta = 1e-6 * np.arange(1, len(keys) + 1)
    left, right = (search.extra_losses(search.evaluate(a * delta)[0]) for a in (-1, 1))
    for key, v in tangent.items():
        assert v[1:] @ delta == pytest.approx(
            (right[key][0] - left[key][0]) / 2, abs=1e-10
        )
    assert search.ends[0].tolist() == [3]
    altered = errors.copy()
    altered[0, 3, 0] += 2.0
    protected = search.additional_guards(altered)
    assert min(v[0] for v in protected[-len(search.anchor) :]) < 0
    restored = extra.reset_groups(p, p, ev, r, p["fit"]["parameters"] | {"c": 0.4})
    assert restored[0]["restored"] == ["buffer"] and not restored[0]["violations"]
