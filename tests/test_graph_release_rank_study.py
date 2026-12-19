"""Small end-to-end controlled assessment with independent reference draws."""

import numpy as np

from scripts.graph_release import rank_study as s


def test_calibration_replay_shift_and_errors():
    case = s.ps.CASES["moderate"]
    _, b = s.ps.generate(case, 1)
    sd = {"y": s.ps.SD}
    env = s.ca.EqualityEnvelope([s.inputs(r) for r in b], sd)
    mu = s.ca._values([r["targets"] for r in b], sd)
    law = s.projection.Mixture(mu[None, :], np.zeros(1), np.ones(1))
    data = mu + np.random.default_rng(42).standard_normal((300, len(mu)))

    def run(x):
        return s._evaluate(case, law, env, x, 7, s.rank.Plan(200, 5))

    a = run(data)
    assert a == run(data + 20)
    m = a["metrics"]
    assert m["rank_challenge_u"] >= 0.8
    assert m["rank_ever_false"] <= 0.05
    assert 5 <= m["draws_at_ban"] <= 199
    assert s._summarize([a, a])["rank_ever_false"]["across_fit_se"] == 0
