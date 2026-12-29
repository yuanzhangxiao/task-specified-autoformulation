"""The spending rule cannot be driven by one dramatic residual or by task labels."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.function_revision import geometry, screen
from scripts.shape_screen.choice import Panel
from tests.test_function_revision_geometry import profile


def panel():
    field, d, p = profile()
    t = geometry.trace(field, d, p)
    a = t.levels(t.axis("u1"))
    # Missing term enters a measured derivative. Include a decoy site and axis.
    r = t.project("y1", (a**2)[:, None])[:, 0]
    return replace(t, panel=Panel(r, t.panel.sizes, t.panel.refit)), [
        {"source": s, "target": k, "active": True} for s, k in sorted(field.model.edges)
    ]


def test_gate_recurs_and_defeats_a_credible_alternative():
    old = np.array([0.1, 0.1, 0.1, 0.1, 0.1])
    assert not screen.comparison(old, [0.0, 0.1, 0.1, 0.1, 0.1])["passes"]
    assert not screen.comparison(old, old * 0.98)["passes"]
    assert not screen.comparison(old, [0.01, 0.1, 0.15, 0.1, 0.09])["passes"]
    assert screen.comparison(old, old * 0.5)["passes"]
    assert not screen.comparison(old * 0.0001, old * 0)["passes"]
    with pytest.raises(ValueError):
        screen.comparison(old, [0.1, 0.1, np.nan, 0.1, 0.2])


def test_screen_ranks_waveforms_and_withholds_unnecessary_calls():
    trace, edges = panel()
    site, info = screen.locate(trace, edges)
    assert site and site.target == "y1" and any(a["name"] == "u1" for a in site.axes)
    assert info["selected"] == site.summary() and site.surface()["rows"]
    (x, y, r, n, g, z), _ = site.projection()
    assert z.shape == (len(r), len(y)) and x.shape == y.shape
    assert n.shape[0] == len(r) and len(set(g)) == 3
    poor = trace.panel.original
    alt = [{"mean": float(poor.mean()), "events": poor.tolist()}]
    assert screen.escalation(site, alt, poor, stable=True)["ask"]
    assert not screen.escalation(site, alt, poor, stable=False)["ask"]
    assert not screen.escalation(site, alt, poor * 0, stable=True)["ask"]
    assert not screen.escalation(site, [], poor, stable=True)["ask"]
    alt = [{"mean": 0, "events": [0.0, 0.0, 0.0]}]
    assert not screen.escalation(site, alt, poor, stable=True)["ask"]


def test_can_refit_or_already_accurate():
    t, edges = panel()
    assert screen.locate(t, [])[0] is None
    for residual in (t.panel.refit[:, 0], np.zeros_like(t.panel.residual)):
        same = replace(t, panel=Panel(residual, t.panel.sizes, t.panel.refit))
        site, info = screen.locate(same, edges)
        assert not site and info["reason"] == "within_refit_space"
    # On a nearly monochromatic input the cubic is mostly a change of gain.
    cube = t.project("y1", (t.levels(t.axis("u1")) ** 3)[:, None])[:, 0]
    same = replace(t, panel=Panel(cube, t.panel.sizes, t.panel.refit))
    assert screen.locate(same, edges)[1]["reason"] == "within_refit_space"
