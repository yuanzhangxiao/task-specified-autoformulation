"""Check graph construction, analytical limits, and age and registry separation."""

import json

import numpy as np
import pytest
from pydantic import ValidationError

from scripts import deg_forecast
from scripts import deg_hybrid_check as check
from scripts import deg_hybrid_common as common
from scripts import deg_hybrid_family as af
from scripts import deg_hybrid_fit as fit


@pytest.fixture
def cellular(monkeypatch):
    """Synthetic cell coefficients, no experimental outputs or patient data."""
    spec = af.cell.Proposal(cap=4, closure="range")
    chosen = {
        "spec": spec.model_dump(),
        "params": af.cell.construct(spec)[1]["parameters"],
    }
    monkeypatch.setattr(af, "frozen", lambda: chosen)
    af.library.cache_clear()
    yield chosen
    af.library.cache_clear()


def make(e, h, t="fixed"):
    return af.Proposal(emergence=e, conversion=h, timing=t)


def test_typed_inventory_and_limits(cellular):
    assert len({s.tag for s in af.proposals()}) == 164
    assert {s.arm for s in af.proposals()} == {
        "control",
        "emergence",
        "conversion",
        "both",
    }
    with pytest.raises(ValidationError):
        make("u*p0", "power")
    spec = make("mutant", "power", "spread")
    with pytest.raises(ValueError, match="domain"):
        spec.expand([-4, 0, 4, 47])
    with pytest.raises(ValueError, match="scale"):
        af.build(spec, {}, 0)
    with pytest.raises(ValueError, match="even"):
        af.library(7)
    with pytest.raises(ValueError, match="grid"):
        af.integrate(np.ones((1, 801)), np.zeros((1, 800)), 8)


def test_auke_original_solution_and_constant_hazard(cellular):
    spec = make("linear", "power")
    x = np.array([-4.7, -0.5, 5.45])
    flow, _ = af.conditional(spec, spec.expand(x))
    np.testing.assert_allclose(flow[0], deg_forecast.emergence(x, steps=8), atol=1e-10)
    spec = make("linear", "flat")
    h = 0.05
    _, stock = af.conditional(spec, spec.expand([np.log(h)]))
    t = np.arange(101)
    np.testing.assert_allclose(stock[0], t / h + np.expm1(-h * t) / h**2, atol=1e-7)


def test_same_signal_identity_and_expansion(cellular):
    raw, cumul = af.library()
    spec = make("mutant", "mutant")
    gain = 0.2
    flow, pool = af.conditional(spec, spec.expand([np.log(gain)]))
    integrated = cumul["mutant"][:, ::8]
    exact = -np.expm1(-gain * integrated) / gain
    np.testing.assert_allclose(pool, exact, atol=1e-7)
    np.testing.assert_allclose(flow, np.diff(integrated - exact, axis=1), atol=1e-7)
    # Remove the first-hit flux from the observed cellular ODE derivative.
    step = 1 / 8
    selection = np.gradient(raw["mutant"], step, axis=1) - raw["firsthit"]
    np.testing.assert_allclose(
        raw["sweep"][:, 200:-1], np.maximum(0, selection[:, 200:-1]), atol=5e-5
    )
    np.testing.assert_allclose(
        raw["share"] * raw["mutant"], raw["advanced"], atol=1e-14
    )


@pytest.mark.parametrize(
    ("e", "h"),
    [
        ("secondhit", "baseQ"),
        ("linear", "baseShare"),
        ("sweep", "power"),
        ("mutant", "baseSweep"),
    ],
)
def test_joint_graph_matches_factored_fit(cellular, e, h):
    spec = make(e, h, "mixture")
    p = spec.expand([fit.STARTS[k][0] for k in spec.free])
    g, f = af.build(spec, p, 0.1)
    d, pool = af.simulate(g, f, ["diagnoses", "lesions"], 16)
    flow, stock = af.conditional(spec, p, 16)
    w = af.mix(p)
    np.testing.assert_allclose(w @ np.diff(d[:, ::16]), 0.1 * (w @ flow), atol=3e-6)
    np.testing.assert_allclose(w @ pool[:, ::16], 0.1 * (w @ stock), atol=3e-6)


def test_profile_and_common_timing(cellular):
    spec = make("linear", "baseShare", "mixture")
    x = np.array([fit.STARTS[k][0] for k in spec.free])
    p = spec.expand(x)
    flow, _ = af.conditional(spec, p)
    years = np.full(12, 1e5)
    y = af.ages.group(af.mix(p) @ flow)[:12] * years * 0.0002
    r, beta, _ = fit.profile(spec, x, y, years)
    assert beta == pytest.approx(0.0002)
    np.testing.assert_allclose(y, r[:12])
    z = common.refit(spec, x[-2:], y, years, 0)
    assert z["error"] < 1e-6
    for n in (7, 11, 13):
        with pytest.raises(ValueError, match="closed bands"):
            fit.profile(spec, x, np.ones(n), np.ones(n))
    with pytest.raises(ValueError, match="mixture"):
        common.refit(spec, x, y, years, 0)


def test_rank_has_no_access_to_oldest_observation():
    rows = [
        {"arm": arm, "tag": f"{arm}{n}", "criterion": n, "turn": n == 2}
        for arm in ("control", "emergence", "conversion", "both")
        for n in (1, 2)
    ]
    assert fit.select(rows)["both"] == {
        "downturn": "both2",
        "unconstrained": "both1",
        "eligible": 1,
        "evaluated": 2,
    }


def test_transfer_level_and_bins():
    rates = np.arange(1.0, 101)
    r = check.bands(rates)
    assert r["tails"] == [88, 90.5, 93]
    assert r["england"][-2:] == [88, 95.5]
    y = 2 * np.array(r["england"])
    years = np.full_like(y, 1e5)
    z = check.score(r, y, years)
    assert z["scale"] == pytest.approx(2)
    assert z["adjusted65"] == pytest.approx(0)
    y[8:] *= 10
    assert check.score(r, y, years)["scale"] == pytest.approx(2)
    with pytest.raises(ValueError, match="positive"):
        check.bands(-rates)
    with pytest.raises(ValueError, match="14"):
        check.score(r, y[:-1], years[:-1])


def test_reject_missing_and_changed_forecasts_before_loading(tmp_path, monkeypatch):
    lock = tmp_path / "predictions.json"
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "LOCK", lock)
    monkeypatch.setattr(check.panel, "load", lambda: pytest.fail("Premature access"))
    with pytest.raises(ValueError, match="Frozen"):
        check.evaluate()
    lock.write_text("{}")
    (tmp_path / "receipt.json").write_text(json.dumps({"digest": "incorrect"}))
    with pytest.raises(ValueError, match="Frozen"):
        check.evaluate()


def test_retrospective_registry_blocks():
    from scripts import deg_hybrid_registries as panel

    ratios = {"half": 0.5}
    observed = np.array([0.5, 0.5, 1.0])
    labels = np.array(["A", "A", "B"])
    out = panel.summarize(ratios, observed, labels)
    assert out == panel.summarize(ratios, observed, labels)
    assert out["half"]["wins"] == 2
    assert out["half"]["error"] == pytest.approx(50 / 3)
    assert out["half"]["difference"] == pytest.approx(-25)
    assert out["carry"]["interval"] == [0.0, 0.0]
    for bad in ({"bad": -1}, {"carry": 0.5}):
        with pytest.raises(ValueError, match="positive"):
            panel.summarize(bad, observed, labels)


def test_figure_maps_observations_and_latent_quantities(monkeypatch):
    from scripts import deg_hybrid_plot as plot

    ages = np.arange(101)
    observed = np.arange(1.0, 14)
    predictions = observed * 2
    row = {"mutant": ages / 100, "stock": ages / 1000, "europe": predictions}
    monkeypatch.setattr(check, "forecasts", lambda: {plot.TAG: row})
    monkeypatch.setattr(
        fit.incidence, "read_counts", lambda _: (observed, np.full(13, 1e5))
    )
    fig = plot.draw()
    try:
        a, b, c = fig.axes
        np.testing.assert_array_equal(a.lines[1].get_ydata(), row["mutant"])
        np.testing.assert_array_equal(b.lines[1].get_ydata(), row["stock"])
        np.testing.assert_array_equal(c.lines[1].get_ydata(), predictions)
        np.testing.assert_allclose(c.collections[0].get_offsets()[:, 1], observed)
    finally:
        plot.plt.close(fig)
