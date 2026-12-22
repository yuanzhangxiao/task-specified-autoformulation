"""Synthetic tests of the optional alignment control and unchanged admission."""

import json

import numpy as np
import pytest

from autoformalism.research.fit_protection import ROUND_OFF
from scripts import orion_aligned_response as aligned
from scripts import orion_response_fit as original
from scripts.coupled_revision import numeric, review
from scripts.orion_coupled_fit import _Panel
from scripts.protected_rehearsal import nominate, policy, response
from tests.test_protected_rehearsal_nominate import example


def _report(rows, names, losses):
    # Reverse dictionary insertion order independently of the callback.
    return {
        "events": {
            r["trajectory_id"]: dict(zip(names[::-1], e[::-1].tolist(), strict=True))
            for r, e in zip(rows[::-1], losses[::-1], strict=True)
        },
        "per_target": dict(zip(names, losses.mean(axis=0).tolist(), strict=True)),
        "nmse": float(losses.mean()),
        "reasons": [],
        "landmarks": [],
        "repeated": [],
        "contrasts": {"scope": "synthetic", "pairs": []},
    }


def _control(*, n=2, unit=1.0, gap=0.0):
    """Shared gain fixes two slopes but worsens another output's worst event."""
    t = np.linspace(0, 1, 21)
    names = ["velocity", "deflection"]
    rows = [
        {
            "trajectory_id": f"trace_{i}",
            "time": t.tolist(),
            "targets": {
                names[0]: (unit * (10 + i) * t).tolist(),
                names[1]: (10 * t).tolist(),
            },
        }
        for i in range(3)
    ]
    focus = {
        "on": "trace_1",
        "off": "trace_0",
        "target": names[0],
        "start": 1,
        "observed": unit,
        "peak_time": 1.0,
    }

    def curves(slopes):
        return np.vstack([np.c_[unit * a * t, b * t] for a, b in slopes])

    origin = curves([(10, 10), (10, 10), (11, 11)])
    offset = curves([(0, 0), (0, 0), (0, gap)])
    shared = curves([(0, 0), (1, 0), (1, 0.03)])
    private = curves([(0, 0), (1, 0), (0, 0)])
    jac = np.stack([shared, private], axis=-1)[:, :, :n]
    truth = curves([(10, 10), (11, 10), (12, 10)])

    def score(z):
        err = (origin + jac @ z - truth) / truth.std(axis=0)
        cells = (err.reshape(len(rows), len(t), -1)[:, 1:] ** 2).mean(axis=1)
        return _report(rows, names, cells)

    def evaluate(z):
        return (origin if z is None else origin + jac @ z) + offset, jac

    return rows, names, focus, evaluate, score


@pytest.mark.parametrize("unit,gap", [(1.0, 0.0), (-1e-4, -0.01), (1e3, 0.01)])
def test_new_direction_clears_worst_event_without_changing_admission(unit, gap):
    rows, names, focus, evaluate, score = _control(unit=unit, gap=gap)
    anchor = score([0, 0])
    previous = original.solve(rows, names, evaluate, focus=focus)
    shared = previous["checkpoints"][0]
    assert shared[0] > 0.8
    assert "worst/deflection" in review.lost(anchor, score(shared))
    seen = []

    def counted(z):
        seen.append(None if z is None else z.tolist())
        return evaluate(z)

    kwargs = {"focus": focus, "references": [anchor]}
    result = aligned.solve(rows, names, counted, **kwargs)
    assert seen[0] is None and 1 < result["calls"] == len(seen) <= 36
    assert json.loads(json.dumps(result, allow_nan=False)) == aligned.solve(
        rows, names, evaluate, **kwargs
    )
    assert result["diagnostics"]["response"] == "fit_grid_adequate"
    assert result["diagnostics"]["tightened_cells"] >= 1
    assert bool(result["diagnostics"]["max_origin_gap"] > 1e-7) == bool(gap)
    zs = result["checkpoints"]
    assert 1 <= len(zs) == len(set(map(tuple, zs))) <= 3
    assert abs(zs[0][0]) < 1e-4 and zs[0][1] > 0.999
    for z in zs:
        assert z in seen and any(z) and np.max(np.abs(z)) <= 1
        assert not review.lost(anchor, score(z))


def test_infeasible_recovery_remains_unresolved():
    # With only the shared gain, the response needs z >= 0.8 while the
    # protected output would suffer at least a 4.85% increase at that point.
    rows, names, focus, evaluate, score = _control(n=1)
    anchor = score([0])
    result = aligned.solve(rows, names, evaluate, focus=focus, references=[anchor])
    assert result["diagnostics"]["response"] == "unresolved"
    for z in result["checkpoints"]:
        assert z[0] < 0.001
        assert not review.lost(anchor, score(z))


def test_recheck_nonlinear_worst_event_at_contracted_checkpoints():
    rows, names, focus, evaluate, score = _control()
    origin, jac = evaluate(None)
    private = jac[:, :, 1]
    side_effect = jac[:, :, 0].copy()
    side_effect[:, 0] = 0

    def curved(z):
        # The companion error is unchanged at either endpoint and locally
        # invisible at zero. Both interpolated checkpoints would worsen it.
        x = 0 if z is None else z[0]
        y = origin + x * private + (x * (1 - x)) ** 2 * side_effect
        derivative = private + 2 * x * (1 - x) * (1 - 2 * x) * side_effect
        return y, derivative[:, :, None]

    result = aligned.solve(rows, names, curved, focus=focus, references=[score([0, 0])])
    assert result["diagnostics"]["rejected"]["contraction"] == 2
    assert result["checkpoints"]
    assert all(z[0] > 0.99 for z in result["checkpoints"])


def test_all_anchors_ties_and_a_new_worst_event():
    rows, names, *_ = _control()
    earlier = np.array([[0.5, 2.0], [0.97, 2.0], [1.0, 1.2]])
    latest = np.array([[0.55, 2.0], [0.97, 2.0], [1.0, 1.2]])
    refs = [_report(rows, names, v) for v in (earlier, latest)]
    panel = _Panel(rows, names)
    current, room = aligned._headroom(panel, refs)
    np.testing.assert_array_equal(current, latest)
    # The old 0.5 event has consumed its full allowance. The 0.97 event
    # cannot become worse than 1, and both ties in column two stay protected.
    expected = np.array([[0, 0], [0.03, 0], [0, 0.12]]) + ROUND_OFF / 2
    np.testing.assert_allclose(room, expected, atol=1e-15)
    assert aligned._headroom(panel, refs[1:])[1][0, 0] > 0.05
    with pytest.raises(ValueError, match="previous"):
        aligned._headroom(panel, [refs[0], _report(rows, names, latest + 0.001)])


@pytest.mark.parametrize("limit", [1, 2, 6, 36, 100])
def test_callback_failures_count_against_the_budget(limit):
    rows, names, focus, evaluate, score = _control()
    seen = []

    def failing(z):
        seen.append(z)
        if z is not None:
            raise ArithmeticError("outside the domain")
        return evaluate(None)

    result = aligned.solve(
        rows, names, failing, focus=focus, references=[score([0, 0])], limit=limit
    )
    assert not result["checkpoints"]
    assert result["calls"] == len(seen) <= min(limit, 36)
    assert result["diagnostics"]["rejected"].get("arithmetic", 0) == len(seen) - 1
    assert result["diagnostics"]["response"] == "unresolved"


def test_invalid_origin_and_references_fail_closed():
    rows, names, focus, _, score = _control()
    ref = score([0, 0])

    def unexpected(z):
        pytest.fail("Invalid scope should fail before callback")

    for refs in (
        [],
        [ref | {"events": {}}],
        [ref | {"per_target": {"bad": 0}}],
        [ref | {"nmse": np.nan}],
        [ref | {"nmse": ref["nmse"] + 1}],
        [ref | {"nmse": -1}],
    ):
        with pytest.raises(ValueError):
            aligned.solve(rows, names, unexpected, focus=focus, references=refs)
    with pytest.raises(ValueError, match="training"):
        aligned.solve(
            [rows[0] | {"split": "validation"}, *rows[1:]],
            names,
            unexpected,
            focus=focus,
            references=[ref],
        )
    with pytest.raises(ValueError, match="budget"):
        aligned.solve(rows, names, unexpected, focus=focus, references=[ref], limit=0)

    def fail(z):
        raise ArithmeticError("unusable origin")

    result = aligned.solve(rows, names, fail, focus=focus, references=[ref])
    assert result["calls"] == 1 and not result["checkpoints"]
    assert result["diagnostics"]["stop"] == "invalid_origin"


@pytest.mark.parametrize("kind", ["direct", "lag"])
def test_real_callback_and_independent_admission_on_synthetic_cascade(kind):
    study, grid, proof, anchor, focus = example(kind)
    ranked = nominate.coordinates(study, grid, anchor["model"], focus)["ranked"]
    proposals = nominate.shortlist(study, proof, grid, anchor["model"], focus)
    offer = next(a for a in proposals["attempts"] if a["route"]["kind"] == kind)
    engine = response.Transform(study, grid, anchor, ranked, offer, wide=True)
    result = aligned.solve(
        study.rows,
        study.team.law.targets,
        engine,
        focus=focus,
        references=[anchor["review"]["report"]],
    )
    assert result["calls"] == engine.engine.calls <= 36
    model = engine.model(result["checkpoints"][0])
    local = engine.study
    check = local.review(model, grid)
    coarse = local.report(model, numeric.replay(local.team, model, grid["check"]))
    check["coarse_adequate"] = policy.match(coarse, focus)["adequate"]
    assert policy.guard(check, [anchor], focus=focus) == []
