"""Behavioral controls for training-only matched interventions."""

from dataclasses import replace

import numpy as np

from scripts.coupled_revision import numeric
from scripts.protected_rehearsal import nominate, policy, search, wiring
from tests.test_protected_rehearsal_wiring import fixture


def example(kind="direct"):
    study, proof, link = fixture()
    law = study.team.law
    grid = {"fit": 1, "check": 2, "fine": 4}
    for j, (r, q) in enumerate(zip(study.rows, law.schedules, strict=True)):
        if j == 1:
            q.signals[:, 0] = law.schedules[0].signals[:, 0]
        q.signals[:, 1] = 0.0
        if j == 1:
            q.signals[5:20, 1] = 1.0
        r["inputs"] = {"u": q.signals[:, 0].tolist(), "b": q.signals[:, 1].tolist()}
    m = study.team.initial()
    start = [1.0] if kind == "direct" else [1.0, np.log(0.8)]
    link = link | {"kind": kind}
    new = wiring.extend(study.team, study.rows, link, start)
    target = numeric.replay(new, wiring.convert(law, m, kind, start), 4).y
    obs = np.split(target, len(study.rows))
    for r, y in zip(study.rows, obs, strict=True):
        r["targets"] = {"height": y[:, 0].tolist()}
    study = replace(
        study,
        observations=obs,
        sd=target.std(axis=0),
        scales={"height": float(target.std())},
    )
    base = search.origin(study, grid)
    focus = policy.missing(base["review"]["report"], study.rows, law.targets)
    assert focus and focus["driver"] == "b" and focus["mandatory"]
    return study, grid, proof, base, focus


def test_exact_filter_at_input_knots():
    tau = np.array([0.5, 3.0, 1e12])
    dt = np.array([0.7, 0.5, 0.8])
    got = nominate.filtered(tau, dt, np.ones(4))
    np.testing.assert_allclose(got, -np.expm1(-np.r_[0, dt.cumsum()][:, None] / tau))
    y = nominate.filtered(tau, dt, np.r_[0.0, dt.cumsum()])
    t = np.r_[0.0, dt.cumsum()][:, None]
    np.testing.assert_allclose(y[:, :2], (t + tau * np.expm1(-t / tau))[:, :2])
    np.testing.assert_allclose(y[:, -1], 0.5 * t[:, 0] ** 2 / 1e12, rtol=1e-10)


def test_new_edge_ranks_high_and_cannot_override_constraint():
    s, grid, proof, base, pair = example()
    test = nominate.shortlist(s, proof, grid, base["model"], pair)
    direct = next(x for x in test["attempts"] if x["route"]["kind"] == "direct")
    assert direct["score"] > 0.99999 and direct["route"]["port"] == 0
    assert nominate.coordinates(s, grid, base["model"], pair)["jacobian"] == 1
    proof["contract"]["excluded"] = [["b", "height", "path"]]
    banned = nominate.shortlist(s, proof, grid, base["model"], pair)
    assert not banned["attempts"] and banned["screen_replays"] == 0


def test_filtered_route_gets_temporal_support():
    s, grid, proof, base, pair = example("lag")
    trial = nominate.shortlist(s, proof, grid, base["model"], pair)
    best = trial["attempts"][0]
    assert best["route"]["kind"] != "direct" and best["score"] > 0.99
