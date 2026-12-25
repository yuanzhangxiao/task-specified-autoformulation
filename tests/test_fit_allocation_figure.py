"""The publication figure may only describe the actual policy and whole systems."""

import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from scripts.fit_allocation import figure, routes
from scripts.transfer_hybrid import records as r


def lead():
    leaf = {"d": 6}
    no = {"d": 0, "next": leaf}
    yes = {"d": 0, "next": {"d": 0}}
    choice = {"ask": "guided_leads", "yes": yes, "no": no}
    return {
        "d": 4,
        "next": {
            "ask": "guided_leads",
            "yes": {"d": 6, "next": choice},
            "no": {"d": 0, "next": choice},
        },
    }


def test_leaf_order_counts_and_missing_runs():
    tree = lead()
    keys = [routes.code(p) for p, _ in figure.decisions(tree)]
    assert keys == ["4-6-0-0", "4-6-0-6", "4-0-0-0", "4-0-0-6"]
    paths = {str(k): {keys[0]: 1} for k in r.SEEDS}
    raw = {"n": 1, "LF": {"learned": {"paths": paths}}}
    assert figure.counts(raw, keys) == [2, 0, 0, 0]
    raw["n"] = 2
    with pytest.raises(ValueError, match="Unaccounted"):
        figure.counts(raw, keys)
    tree["next"]["ask"] = "fitting_agrees"
    with pytest.raises(ValueError, match="lead-based"):
        list(figure.decisions(tree))


def test_drawing_checks_comparisons():
    x = {"difference": 0, "online": 0.3, "ci": [-0.03, 0.02]}
    dist = {str(k): {"4-6-0-0": 1} for k in r.SEEDS}
    pair = {k: {"mean": -0.02, "ci": [-0.035, 0.01]} for k in ("D", "s18", "s00")}
    q = {"error": 0.3, "against": pair}
    samples = {"n": 1, "LF": {"method": {"learned": {"primary": q}}}}
    table = {"n": 1, "LF": {"learned": {"error": x, "paths": dist}}}
    stats = dict.fromkeys(("simulated", "unfamiliar_rig"), samples)
    exchange = dict.fromkeys(stats, table)
    with pytest.raises(ValueError, match="separate group"):
        figure.picture(lead(), {"simulated": samples}, exchange)
    fig = figure.picture(lead(), stats, exchange)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    assert len(fig.axes[0].patches) == 3 + 4 * 24
    for t in fig.axes[0].texts:
        assert fig.bbox.contains(*t.get_window_extent().get_points()[0])
        assert fig.bbox.contains(*t.get_window_extent().get_points()[1])
    x["online"] = 0.5
    with pytest.raises(ValueError, match="Inconsistent"):
        figure.picture(lead(), stats, exchange)
