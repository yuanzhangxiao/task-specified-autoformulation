"""Failure cases, weak evidence, work accounting and restart integrity."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import rate_stopping as stop
from autoformalism.research.revision_rate_coordinates import identify
from autoformalism.staged_topology import content_hash
from scripts import assess_stopping_revision as assess
from scripts import run_stopping_revision as trial
from tests.test_revision_feasibility import _example


def _shot(obj, m):
    obj.engine.set_resolution(m)
    rate = identify(obj)
    x = rate.change(obj.engine.start, m)
    return {
        "bound": m,
        "grid": [m, 2 * m],
        "parameters": dict(zip(obj.engine.keys, x.tolist(), strict=True)),
        "at_bound": True,
        "rate": m,
        "grid_gap": 1e-5,
        "loss": 0.033,
        "passed": True,
        "attempt": {"training_nmse": 0.03, "terminal_matches": True, "stop": "ok"},
    }


def test_guard_each_event_even_with_nearly_unchanged_overall_loss():
    obj = _example()
    e = obj.engine
    ref = e.obs.copy()
    ref[0, 4:] += e.scale[0]
    changed = ref.copy()
    changed[0, 1] += 0.001 * e.scale[0]
    result = stop.compare(obj, ref, changed)
    assert abs(result["relative_gain"]) < 1e-5
    assert result["event_regressions"] == ["train_0"]
    assert not result["stable"]
    with pytest.raises(ValueError, match="Unaligned"):
        stop.compare(obj, ref, ref[:, 1:])
    changed[0, 2] = np.nan
    with pytest.raises(ArithmeticError):
        stop.compare(obj, ref, changed)


def test_protect_a_small_input_contrast_amid_large_common_motion():
    obj = _example()
    e = obj.engine
    on, off, peak, *_ = obj.pairs[0]
    e.obs[obj.channel, on] = e.obs[obj.channel, off] + e.scale[obj.channel] * 0.01
    before = e.obs + e.scale[:, None]
    after = before.copy()
    after[obj.channel, on.start + peak] += 0.001 * e.scale[obj.channel]
    change = stop.compare(obj, before, after)
    assert abs(change["relative_gain"]) < stop.POLICY["relative_loss"]
    assert change["contrast_fraction"] == pytest.approx(0.1)
    assert not change["event_regressions"] and not change["stable"]


def test_both_starts_and_valid_grid_required():
    obj = _example()
    a, b = _shot(obj, 4), _shot(obj, 8)
    for bad in (
        b | {"passed": False},
        b | {"attempt": b["attempt"] | {"terminal_matches": False}},
        b | {"attempt": b["attempt"] | {"stop": "budget"}},
        b | {"attempt": b["attempt"] | {"training_nmse": 0.04}},
    ):
        decision = stop.advance(obj, {}, [a, a], [b, bad])
        assert decision["action"] == "recover"
        assert decision["rate_support"] == "undetermined"
    with pytest.raises(ValueError, match="successive"):
        stop.advance(obj, {}, [a], [b, b])
    with pytest.raises(ValueError, match="ceiling"):
        stop.advance(obj, {}, [a, a], [b, b | {"rate": 9}])
    for m, action in ((8, "refine"), (32, "resolution_limit")):
        a, b = _shot(obj, m // 2), _shot(obj, m)
        decision = stop.advance(obj, {}, [a, a], [b, b | {"grid_gap": 0.002}])
        assert decision["action"] == action
        assert decision["rate_support"] == "undetermined"


def test_withhold_when_nuisance_can_reproduce_the_rate_column():
    obj = _example()
    e = obj.engine
    x = e.start.copy()
    index = identify(obj).index

    def predict(point):
        # Two equal non-rate sensitivities make the nuisance matrix singular.
        return np.ones_like(e.obs) * sum(point)

    screen = stop._interior_screen(obj, x, predict(x), predict, index)
    assert screen["status"] == "uncertain_nuisance_rank"
    obj.low[index] = x[index]
    assert (
        stop._interior_screen(obj, x, predict(x), predict, index)["status"] == "bound"
    )


def test_charge_extra_fine_replays_and_require_identical_solver_prefix():
    obj = _example()
    history = [{"calls": m, "grid": [m, 2 * m]} for m in (4, 8, 16, 32)]
    decision = {
        "steps": 4,
        "replays": 6,
        "finer_replays": 4,
        "probes": [{"qualification": {}}],
    }
    trace = [{"shots": [content_hash(history[0])] * 2, "decision": decision}]
    result = assess._work(obj, [history, history], trace)
    # Two factual trajectories, one removal and one toggle, each with two intervals.
    assert result["early"] == {"calls": 8, "solver_steps": 8 * 4 * 6}
    assert result["extra_steps"] == 8 * (6 * 4 + 6 * (3 * 4 + 2 + 2)) + 16 * 4 * 4
    assert result["full"]["calls"] == 120
    trace[0]["shots"][0] = "changed"
    with pytest.raises(ValueError, match="differs"):
        assess._work(obj, [history, history], trace)


def test_resume_never_replaces_a_sealed_decision(tmp_path):
    args = (tmp_path, "decisions", "case-8")
    result = trial._checkpoint(*args, ["p"], lambda: {"x": 2})
    sealed_write(tmp_path / "frozen.json", {"plan": "p"})
    assert trial._checkpoint(*args, ["p"], lambda: pytest.fail("reran")) == result
    with pytest.raises(ValueError, match="Upstream identity"):
        trial._checkpoint(*args, ["different"], lambda: {})
    with pytest.raises(ValueError, match="Missing frozen"):
        trial._checkpoint(tmp_path, "runs", "case-8", ["p"], lambda: {})
