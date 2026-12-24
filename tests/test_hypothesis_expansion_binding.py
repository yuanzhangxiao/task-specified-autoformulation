"""Check the compiled proposals against an independent optical sensor."""

import math

import numpy as np
import pytest

from scripts.coupled_revision.numeric import Engine
from scripts.hypothesis_expansion import binding as b
from scripts.hypothesis_expansion import certificate as c
from scripts.hypothesis_expansion import rational as ar
from scripts.latent_predictions import composition, fit
from scripts.latent_predictions import dynamics as dyn
from tests.test_latent_predictions_dynamics import sensor


@pytest.mark.parametrize("kind", c.original())
def test_reproduce_all_four_old_laws(kind):
    law, item, events = sensor(gain=1, feedback=0.2, second=-1.0)
    cal = dyn.Scale(4, 3)
    old = (
        composition.compose(law, item, events, cal)
        if kind == composition.FAMILY
        else dyn.compile_law(law, item, events, cal, kind)
    )
    new = b.construct(law, item, events, cal, c.compile_family(c.original()[kind]))
    x, y = [
        Engine(model, 4, model.free, np.full(2, dyn.LIMIT))(np.array([0.12, -0.1]))
        for model in (old, new)
    ]
    for a, b_ in zip(x, y, strict=True):
        np.testing.assert_allclose(a, b_, rtol=2e-12, atol=1e-11)


@pytest.mark.parametrize(
    "spec",
    [
        {"readout": "v**2"},
        {"drive": "v**2/(1+v**2)", "speed": "v", "direct": "v/(1+v)"},
        {"drive": "v+v**2", "stages": "two", "readout": "v**2/(1+v)", "speed": "1+v"},
    ],
)
def test_input_rescaling_arbitrary_starts_and_gain_gradient(spec):
    law, item, events = sensor(gain=0.5, feedback=0.12, second=-0.2)
    cal = dyn.Scale(4.5, 4.0)
    family = c.compile_family(c.original()["single"] | spec)
    law2 = b.construct(law, item, events, cal, family)
    run = Engine(law2, 4, law2.free, np.full(2, dyn.LIMIT))
    z = np.array([-0.2, 0.07])
    y, j = run(z)
    start = Engine(law, 4)().y.reshape(2, -1, 2)[:, 0, :]
    np.testing.assert_allclose(y.reshape(2, -1, 2)[:, 0, :], start, atol=1e-10)
    for i, h in enumerate(np.eye(2) * 1e-6):
        np.testing.assert_allclose(
            j[:, :, i], (run(z + h)[0] - run(z - h)[0]) / 2e-6, atol=1e-7, rtol=1e-6
        )


def test_inverse_saturated_and_zero_velocity():
    fn = ar.parse("v**2/(v**2+1)")
    assert b.inverse(fn, -0.5) == pytest.approx(-1)
    for invalid in (-1, 1, 2, math.nan):
        with pytest.raises(b.UnsupportedStart):
            b.inverse(fn, invalid)
    law, item, events = sensor()
    form = c.compile_family(c.original()["single"] | {"readout": "v/(1+v)"})
    with pytest.raises(b.UnsupportedStart):
        b.construct(law, item, events, dyn.Scale(7, 1), form)


def test_off_library_hypothesis_recovers_two_parameters_and_beats_old_laws():
    law, item, events = sensor(second=-0.7)
    cal = dyn.Scale(5.0, 4.0)
    claim = {
        "onset": "flat_tangent",
        "doubling": "more_than_twice",
        "after": "declining",
    }
    selected = c.compile_family(c.control(claim))
    truth = np.array([1.3, 0.8])
    rows = []
    for s, ev in zip(law.schedules, events, strict=True):
        v = truth[0] * s.start[0] * (1 - np.exp(-ev["time"] / truth[1]))
        targets = {
            "light": np.full_like(v, 5 + 4 * s.start[0]),
            "sensor": -1 - 8 * v * abs(v),
        }
        rows.append(ev | {"targets": targets, "trajectory_id": f"train_{len(rows)}"})

    def optimize(form):
        model = b.construct(law, item, events, cal, form)
        return fit.optimize(model, 4, rows, {"light": 1.0, "sensor": 1.0})

    result = optimize(selected)
    assert result["calls"] <= 36 and result["fit_nmse"] < 1e-14
    np.testing.assert_allclose(np.exp(result["params"]), truth, atol=1e-7)
    for old in c.original().values():
        assert optimize(c.compile_family(old))["fit_nmse"] > 1e-3
    with pytest.raises(ValueError):
        fit.optimize(
            law,
            4,
            [row | {"split": "val"} for row in rows],
            {"light": 1.0, "sensor": 1.0},
        )
