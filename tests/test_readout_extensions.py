"""Synthetic checks of bounded proposals against the frozen readout fit."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import readout_discovery as d
from autoformalism.research import readout_extensions as ext
from autoformalism.research.staged_fit_search import Search
from tests.test_readout_discovery import engine


@pytest.fixture(scope="module")
def panel():
    """An upstream fitted parameter differs from the nominal formula start."""
    base = engine()
    spec = base.spec
    spec["formula"]["parameters"]["factor"] = 2.0
    spec["formula"]["equations"]["ramp"] = "slope*factor"
    e = Search(base.contract, spec, base.train, {"unused_inputs": [], "fixed": {}}, 100)
    params = e.formula["parameters"] | {"factor": 1.0}
    caps = np.ones(3)
    shared = d.screen(e, params, [], caps, initial=1.0, omit_groups=False, ordered=True)
    return e, params, [], caps, shared


def test_one_simulation_sweep_reproduces_control_and_nonlinear_replays(
    panel, monkeypatch
):
    e, params, _, caps, shared = panel
    before = deepcopy(e.spec)
    original = d._simulations
    calls = []

    def count(*args):
        calls.append(args[-2:])
        yield from original(*args)

    monkeypatch.setattr(d, "_simulations", count)
    fits = ext.extend(
        *panel,
        {
            "control": ["H*signal"],
            "saturating": ["tanh(H)*signal"],
            "quotient": ["H*signal/(1+signal)"],
            "square": ["H*signal*stock**2"],
            "log": ["log(1+H)*signal"],
            "tied": ["H"],
        },
    )
    assert calls == [(shared["grid"], 1.0)]
    assert all(r["attempts"] == 25 for r in fits.values())
    expected = shared["ordered"][d.LAG + "*signal"]
    for key in ("gains", "tau", "nmse", "per_event"):
        assert fits["control"]["best"][key] == pytest.approx(expected[key])
    # At a common initial lag the H-only proposal cannot order unequal labels.
    assert fits["tied"]["unresolved"] == 25
    assert fits["tied"]["best"] is fits["tied"]["spec"] is None
    json.dumps(fits, allow_nan=False)

    original_values = e.model.run(e.records, e.vector(params))
    for key in ("control", "saturating", "quotient", "square", "log"):
        row = fits[key]
        spec, point = row["spec"], row["best"]["parameters"]
        assert point["factor"] == 1.0
        assert not set(d.context(e).old_keys).intersection(point)
        assert spec["evidence"]["assignments"][0]["memory_states"] == [d.LAG]
        assert spec["graph"]["initializers"][d.LAG]["public_initials"] == []
        child = Search(
            e.contract, spec, e.train, {"unused_inputs": [], "fixed": {}}, 100
        )
        child.set_resolution(16)
        values = child.model.run(child.records, child.vector(point))
        target = child.names.index("out")
        for (y, _), (old, _) in zip(values, original_values, strict=True):
            np.testing.assert_allclose(
                np.delete(y, target, 0), np.delete(old, target, 0)
            )
        pred = np.vstack([y[target] for y, _ in values])
        observed = e.obs[target].reshape(pred.shape)
        errors = (pred[:, 1:] - observed[:, 1:]) / e.scales["out"]
        loss = (errors**2).mean(axis=1)
        np.testing.assert_allclose(loss, row["best"]["per_event"], atol=1e-13)
        assert np.all(loss <= caps + 2e-8)
        gap = observed[:, 0, None] - observed[:, 0]
        predicted = pred[:, 0, None] - pred[:, 0]
        assert np.all(predicted[gap > 0] >= 0.5 * gap[gap > 0] - 1e-12)
    assert before == e.spec


def test_extra_rows_supply_constraints_only_and_inactive_proposals_abstain(
    panel, monkeypatch
):
    e, params, _, caps, shared = panel
    row = e.rows[0]
    label = row.model_copy(
        update={"targets": row.targets | {"out": [999] * len(row.time)}}
    )
    terms = {"probe": ["H*signal"]}
    first = ext.extend(e, params, [row], caps, shared, terms)
    assert first == ext.extend(e, params, [label], caps, shared, terms)
    monkeypatch.setattr(ext, "fit_ordered", lambda *args, **kw: np.array([1.0, 0.0]))
    inactive = ext.extend(*panel, terms)["probe"]
    assert inactive["inactive"] == 25
    assert inactive["unresolved"] == 0
    assert inactive["spec"] is inactive["best"] is None


@pytest.mark.parametrize(
    "batch",
    [
        {},
        {str(i): ["H"] for i in range(7)},
        {"../escape": ["H"]},
        {"ok": ["H"], "bad": ["H*unknown"]},
        {"ok": ["H"], "bad": ["H*__import__('os')"]},
        {"a": ["H*signal"], "b": ["signal*H"]},
    ],
)
def test_batch_rejected_before_any_simulation(panel, batch, monkeypatch):
    monkeypatch.setattr(d, "_simulations", lambda *a: pytest.fail("simulation"))
    with pytest.raises(ValueError):
        ext.extend(*panel, batch)


def test_mismatched_parent_panel_or_budget_is_rejected(panel):
    e, params, _, caps, shared = panel
    proposals = {"probe": ["H*signal"]}
    for mismatch in (
        {"ids": shared["ids"][::-1]},
        {"initial": 2.0},
        {"grid": shared["grid"][:-1]},
        {"scales": shared["scales"] | {"signal": 300.0}},
    ):
        with pytest.raises(ValueError, match=r"screen|scales"):
            ext.extend(e, params, [], caps, shared | mismatch, proposals)
    with pytest.raises(ValueError, match="training"):
        other = e.rows[0].model_copy(update={"trajectory_id": "validation_001"})
        ext.extend(e, params, [other], caps, shared, proposals)
    with pytest.raises(ValueError, match=r"parameter|vector"):
        ext.extend(e, {}, [], caps, shared, proposals)
    with pytest.raises(ValueError, match="budgets"):
        ext.extend(e, params, [], np.array([1, 1, np.nan]), shared, proposals)
