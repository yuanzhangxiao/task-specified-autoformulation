"""Cancel the existing correction in the tangent, then fit one replacement."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.function_revision import renewal, screen
from scripts.shape_screen.choice import Panel
from tests.test_function_revision_screen import panel


def test_subtracting_an_existing_correction_does_not_buy_a_second_gain():
    t, edges = panel()
    site, _ = screen.locate(t, edges)
    rng = np.random.default_rng(2326)
    n = len(t.panel.residual)
    col = rng.normal(size=n)
    old = Panel(t.panel.residual, t.panel.sizes, np.column_stack((t.panel.refit, col)))
    start = replace(site, trace=replace(t, panel=old))
    proposed = renewal.replacement(start, -0.3)
    design = proposed.trace.panel
    assert np.allclose(design.refit, t.panel.refit)
    assert np.allclose(design.residual, t.panel.residual - 0.3 * col)
    new = rng.normal(size=n)
    weights = rng.normal(size=t.panel.refit.shape[1])
    assert np.allclose(
        design.residual - design.refit @ weights - 0.5 * new,
        old.residual - old.refit @ np.r_[weights, 0.3] - 0.5 * new,
    )
    with pytest.raises(ValueError):
        renewal.replacement(site, float("nan"))


def test_renewal_requires_same_port_and_varying_active_drivers():
    t, edges = panel()
    site, _ = screen.locate(t, edges)
    old = {
        "addition": {"axes": site.axes, "target": site.target},
        "result": {"edges": []},
    }
    blocked, probe = renewal.recheck(None, site, old)
    assert blocked["reason"] == "inactive_after_fit" and probe is None
    with pytest.raises(ValueError):
        renewal.recheck(
            None, site, old | {"addition": old["addition"] | {"target": "missing"}}
        )
    a = {"operation": "sin(T)", "settings": [1], "template": "A*X"}
    pool = {"ranked": [{"term": a, "eligible": True, "scale": 0.23}]}
    assert not renewal.reserve(site, pool, [{"addition": {"term": a, "scale": 1.0}}])
