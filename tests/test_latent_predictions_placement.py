"""Check order of operations on an independent signed sensor in unusual units."""

import numpy as np
import pytest

from scripts.coupled_revision.numeric import Engine
from scripts.latent_predictions import dynamics as dyn
from scripts.latent_predictions import readout
from tests.test_latent_predictions_dynamics import sensor


@pytest.mark.parametrize("amplitude", [0.15, 1.0, 3.9])
def test_same_endpoints_but_distinct_transients(amplitude):
    tau = 0.75
    t = readout.optimal_time(amplitude, tau)

    def gap(x):
        q = 1 - np.exp(-x / tau)
        return q * amplitude / (1 + q * amplitude) - q * amplitude / (1 + amplitude)

    assert gap(t) > 0
    assert gap(0) == 0 and abs(gap(200)) < 1e-12
    assert gap(t) > max(gap(t - 0.001), gap(t + 0.001))
    assert gap(t) >= max(gap(np.linspace(0, 10, 10001)))
    with pytest.raises(ValueError):
        readout.optimal_time(-amplitude, tau)


def test_shifted_units_signed_readout_with_same_gain_and_delay():
    law, item, events = sensor()
    cal = dyn.Scale(5.0, 4.0)
    model = readout.construct(law, item, events, cal)
    assert model.free == [0, 1]
    y = Engine(model, 8)().y[:, 1].reshape(2, -1)
    u = 1 - np.exp(-events[0]["time"])
    np.testing.assert_allclose(y[0], -1 - 8 * u / (1 + u), atol=1e-8)
    prior = dyn.compile_law(law, item, events, cal, "saturating")
    before = Engine(prior, 8)().y[:, 1].reshape(2, -1)[0]
    np.testing.assert_allclose(before, -1 - 4 * u, atol=1e-8)
    assert np.all(y[0][1:] < before[1:])
    assert law.schedules[0].signals.shape[1] == 0
    with pytest.raises(readout.UnsupportedStart):
        readout.construct(law, item, events, dyn.Scale(4, 4))


@pytest.mark.parametrize("center", [4.5, 5.0, 5.5])
def test_start_and_feedback_jacobian_under_all_gains(center):
    law, item, events = sensor(gain=1, feedback=0.2)
    model = readout.construct(law, item, events, dyn.Scale(center, 3.0))
    eng = Engine(model, 4, model.free, np.full(2, dyn.LIMIT))
    pos = np.array([0.23, -0.16])
    y, j = eng(pos)
    for a in [-1, 0, 1]:
        run = eng(np.array([float(a), 0.0]))[0].reshape(2, -1, 2)
        reference = Engine(law, 4)().y.reshape(2, -1, 2)
        np.testing.assert_allclose(run[:, 0], reference[:, 0], atol=1e-10)
    for i, b in enumerate(np.eye(2) * 1e-5):
        diff = (eng(pos + b)[0] - eng(pos - b)[0]) / 2e-5
        np.testing.assert_allclose(j[:, :, i], diff, atol=2e-7, rtol=1e-6)
    assert np.isfinite(y).all()


def placement_fixture():
    from scripts.latent_predictions import placement, placement_score, selection
    from tests.test_latent_predictions_evaluation import illustration, synthetic

    book, plots = illustration()
    task, public, route, models, _, _ = synthetic(3, -1, "shutter")
    context = selection.make_menu(route, task, public)
    before = models["saturating"]["fitted"]
    base = models["single"]["fitted"]
    src = base["curves"][0]
    z = -(np.array(src["a"]) + 3) / 3
    y = -3 - 3 * z / (1 + z)
    after = base | {"curves": [src | {"a": y.tolist()}]}
    design = placement.choose(context, models, after)
    result = {"extra": False, "optimum": {"calls": 1}}
    for split, goal in (("train", "serial"), ("val", "single")):
        if split == "val":
            other = synthetic(3, -1, "shutter", True)[1] | {"split": "val"}
            context = selection.make_menu(route, task, other)
        truth = models[goal]["fitted"]["curves"][0]
        events = [
            {
                "trajectory_id": "sample",
                "targets": {"stimulus": truth["d"], "output": truth["a"]},
            }
        ]
        history = book["panels"]["j"]["scores"][split]
        result[split] = placement_score.compare(
            context, design, before, after, events, task, "output", history
        )
        plots["j"][split][0]["predictions"]["fitted"]["after"] = y.tolist()
    panels = {"j": result}
    return book | {
        "placement": {"panels": panels, "counts": placement_score.summarize(panels)}
    }, plots


def test_placement_check_requires_confirmed_test_and_preserves_unsupported():
    from scripts.latent_predictions import placement_score, publish

    book, curves = placement_fixture()
    p = book["placement"]
    rows = list(publish.placement_rows(p, book))
    assert rows[0]["actual"] == "before"  # negative receiver sign
    assert rows[1]["issue"] == "constant_input"
    assert rows[1]["before"] is None
    assert p["counts"]["frozen"]["val"]["local"] == {"constant_input": 1}
    assert "pChart" in publish.html(book, curves)
    with_warning = {"warnings": ["unavailable"]}
    assert placement_score.expanded((), {"issue": None}, with_warning) == {
        "issue": "placement_unavailable"
    }


def test_expanded_test_cannot_forget_an_initial_match():
    from scripts.latent_predictions import placement_score, selection
    from tests.test_latent_predictions_evaluation import score, select, synthetic

    data = synthetic(3, -1, "shutter")
    task, public, route, models, *_ = data
    old = score(data, select(data), "single")["contrasts"]["fitted"]["saturating"][
        "choices"
    ]["all"]
    context = selection.make_menu(route, task, public)
    expanded = placement_score.expanded(context, old, models["single"]["fitted"])
    assert expanded["previous"] == "single"
    assert expanded["status"] == "both"
