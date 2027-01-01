"""Active legs can be observationally silent, or vary only on other commands."""

from dataclasses import asdict

import numpy as np

from scripts.feedback_paths import graph, integrate
from scripts.information_revision import checks
from scripts.information_revision.evidence import Evidence
from scripts.joint_fitting import recovery
from tests.test_protected_functions_routes import matched_problem


def test_two_opposing_paths_have_nonzero_edges_but_zero_totals():
    p, _, parent = matched_problem()
    ev = Evidence(p.data)
    raw = parent["model"]
    base = graph.restore(p.data.brief, raw)
    flow = graph.Flow
    # Exact DC and transient cancellation through twin filters. Keep a real
    # influence from the designated first input so the graph itself is active.
    model = graph.Model(
        ("zero", "zero"),
        (
            flow(("+z1",), "level", ("u1",)),
            flow(("-y1",), "level", ("y1",)),
            flow(("+z1", "+z2"), "level", ("u2",), True),
            flow(("-z1",), "level", ("z1",)),
            flow(("-z2",), "level", ("z2",)),
            flow(("+y1",), "level", ("z1",)),
            flow(("-y1",), "level", ("z2",)),
        ),
    )
    assert base != model
    field = integrate.Field.build(p.data.brief, model)

    def record(gain):
        theta = np.array([0.3, 0.4, 0.8, 0.6, 0.6, 0.4, gain])
        result = recovery.assess(p.data.brief, p.data.data, field, theta)
        assert not result["issues"] and all(e["active"] for e in result["edges"])
        return {"model": asdict(model), "result": result, "addition": None}

    canceled, live = record(0.4), record(0.35)
    assert not ev.bound(canceled)["inactive_only"]
    report = checks.collect(ev, canceled, before=parent)
    assert report["silent_despite_path"]
    assert report["decision"] == "review_activation"
    assert report["focus"]["visible"] == 0
    assert "lost_empirical_distinction" in checks.preservation(ev, live, canceled)
    assert not checks.preservation(ev, canceled, live)
