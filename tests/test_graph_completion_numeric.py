"""Exercise a tied nonlinear fit on a freshly constructed artificial control."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from scripts.feedback_paths import graph, integrate
from scripts.flow_verifier import engine
from scripts.graph_completion import numeric, offers, relays, trace
from scripts.independent_verifier.training import Training
from scripts.information_revision import resolution
from scripts.information_revision.intervals import Intervals
from scripts.model_discovery.inputs import Problem
from scripts.robust_transfer import solver
from scripts.robust_transfer.surgery import Seed
from tests.test_flow_verifier_engine import reading
from tests.test_independent_verifier_measurement import law
from tests.test_process_evidence_interpret import B


def artificial(*, repeated=False):
    channels = [
        (c if c.role != "targets" else c.model_copy(update={"domain": "nonnegative"}))
        for c in B.task.channels
    ]
    brief = replace(B, task=B.task.model_copy(update={"channels": channels}))
    rows = []
    t = np.linspace(0, 9, 28)
    for i in range(6):
        k = i // 2
        a = np.sin(t * (1 + k)) * (k > 0)
        if repeated:
            a[t < 1.5] = 0.0
        b = np.cos(t * (1 + i) / 5)
        rows.append(
            {
                "trajectory_id": f"train_x{i}",
                "time": t.tolist(),
                "inputs": {"drive": a.tolist()},
                "auxiliaries": {"load": b.tolist()},
                "covariates": {},
                "targets": {"position": [0.2 + 0.1 * k, *([1.0] * (len(t) - 1))]},
            }
        )
    sampling = Training.prepare(brief, rows)
    # No latent interpretation is encoded in the public word 'instrument'.
    move = offers.process
    model = graph.Model(
        ("signed",),
        (
            move("y1", ("z1", "z1")),
            move("y1", ("y1",), drain=True, free=False),
            move("z1", ("u1",)),
            move("z1", ("u2",)),
            move("z1", ("z1",), drain=True, free=False),
        ),
    )
    f = integrate.Field.build(brief, model)
    mesh = sampling.data.mesh
    state, _ = integrate.Integrator(f, mesh, 16).run(
        np.array([0.14, 0.09, 0.15, -0.11, 0.18, -0.07])
    )
    curves = mesh.outputs(state, [integrate.inputs(r) for r in rows], ["position"])
    clean = Training.prepare(
        brief, [r | {"targets": h} for r, h in zip(rows, curves, strict=True)]
    )
    c = engine.context(
        clean,
        reading("route_via"),
        law() | {"post_start_errors": "none", "target_sd": {"position": 0.0}},
    )
    p = Problem(clean, c, (), {})
    g = graph.Model(
        ("signed",),
        (
            move("y1", ("z1", "z1")),
            move("y1", ("y1",), drain=True, free=False),
            move("z1", ("u1",)),
            move("z1", ("u1", "u2")),
            move("z1", ("z1",), drain=True, free=False),
        ),
    )
    parent = Seed(asdict(g), [0.15, 0.09, 0.15, -0.12, 0.18, -0.075], None)
    result = resolution.at(clean, parent, 1)
    review = resolution.review(p, parent, result)
    return (
        p,
        g,
        {"model": parent.model, "addition": None, "result": result, "review": review},
    )


def test_projected_fit_keeps_sign_and_saves_actual_parameters():
    p, g, parent = artificial()
    ev = Intervals(p.data)
    d = trace.diagnose(ev, parent["model"])
    assert d.gaps and d.total > 0
    items, _ = relays.menu(p, ev, d, g, "square")
    assert items
    offer = items[0]
    f = offers.check_flow(p.data, offer)
    c = numeric.Coordinates.make(p.data, f, offer)
    assert len(c.x) < len(offer.seed.theta)
    assert np.allclose(c.image(c.x)[0], offer.seed.theta)
    x = np.random.default_rng(4).normal(size=len(c.x))
    delta = np.arange(len(c.x)) / len(c.x)
    _, derivative = c.image(x)
    np.testing.assert_allclose(
        (c.image(x + 1e-5 * delta)[0] - c.image(x - 1e-5 * delta)[0]) / 2e-5,
        derivative @ delta,
        atol=1.0e-9,
    )
    result = numeric.solve(ev, offer)
    solver._check(ev.t, offer.seed, result)
    assert result["work"]["calls"] <= 108 and 1 <= len(result["audits"]) <= 2
    assert any(not s["issues"] and s["loss"] < 1e-3 for s in result["audits"])
    with pytest.raises(ValueError, match="Square"):
        offers.check_flow(
            p.data,
            replace(
                offer,
                square=replace(offer.square, root=(1.0,) * len(offer.square.names)),
            ),
        )


def test_cold_fit_uses_subset_only():
    p, _, parent = artificial()
    seeds = numeric.cold(p.data, parent["model"])
    assert len(seeds) == 2
    assert seeds[0].seed.theta != seeds[1].seed.theta
    report = numeric.solve(Intervals(p.data), seeds[0])
    solver._check(p.data, seeds[0].seed, report)
    assert report["work"]["calls"] <= 108 and report["expanded"] == report["parameters"]
