"""Graph and coefficient explanations have distinct positive and negative controls."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scripts.coupled_revision import numeric
from scripts.protected_rehearsal import policy, response, search, wiring
from tests.test_protected_rehearsal_nominate import example


@pytest.mark.parametrize("kind", ["direct", "lag"])
def test_automatic_recovery_distinguishes_new_edge_and_memory(
    tmp_path, kind, monkeypatch
):
    study, grid, proof, base, focus = example(kind)
    job = search.Search(study, tmp_path, "solution", grid)
    selected, log, info = response.recover(job, proof, [base])
    assert info["outcome"] == "graph_repaired"
    assert selected["route"]["kind"] == kind
    assert policy.error(selected) < 1e-9
    assert policy.match(selected["review"]["report"], focus)["adequate"]
    assert selected["review"]["coarse_adequate"]
    assert 1 <= len(log) <= 6 and all(1 <= a["calls"] <= 36 for a in log)
    assert log[0]["tag"] == "focused0" and log[1]["tag"] == "focused1"
    assert any(
        any("missed_response" in q["violations"] for q in a["audits"]) for a in log
    )
    if kind == "lag":
        assert np.exp(selected["model"]["point"][2]) == pytest.approx(0.8, abs=0.002)

    def no_repeat(*a, **k):
        raise AssertionError("Called a solver after resuming")

    monkeypatch.setattr(response.orion_response_fit, "solve", no_repeat)
    assert response.recover(job, proof, [base]) == (selected, log, info)


def test_prohibition_cannot_be_overruled_by_fit(tmp_path: Path):
    s, g, p, b, _ = example()
    p["contract"]["excluded"] = [["b", "height", "path"]]
    selected, logs, info = response.recover(
        search.Search(s, tmp_path, "locked", g), p, [b]
    )
    assert selected == b and info["outcome"] == "no_legal_route"
    assert len(logs) == 2 and info["graph"]["legal"] == 0


def test_narrow_or_wide_refit_before_spending_graph_budget(tmp_path):
    s, grid, p, _, focus = example()
    route = {"kind": "direct", "port": 0, "driver": "b", "scale": 1.0}
    new = wiring.extend(s.team, s.rows, route, [0.23])
    # Treat the existing signed gain as a free, nonzero coefficient in the parent.
    from scripts.coupled_revision.system import System

    s = replace(s, team=System(new.law, new.low, new.high, new.contract))
    b = search.origin(s, grid)
    answer, logs, info = response.recover(
        search.Search(s, tmp_path, "locked", grid), p, [b]
    )
    assert info["outcome"] == "refit_repaired" and info["graph"] is None
    assert len(logs) == 2 and answer["route"] is None
    assert policy.match(answer["review"]["report"], focus)["adequate"]
    assert answer["model"]["point"][-1] == pytest.approx(1, abs=1e-4)
    last, log, detail = response.recover(
        search.Search(s, tmp_path / "next", "again", grid), p, [answer]
    )
    assert (
        last == answer
        and not log
        and detail["outcome"] == "no_failed_informative_response"
    )


def test_sign_preserving_sensitivity_and_jacobian():
    s, grid, _, b, _ = example()
    for v in (-1.0, 1.0):
        s.team.low[0], s.team.high[0] = (-6, 6)
        s.team.law.point[0] = v
        b["model"]["point"][0] = v
        fit = response.Transform(s, grid, b, [0], wide=True)
        z = np.array([0.21])
        assert abs(fit.model(np.array([1.0]))["point"][0]) == pytest.approx(6.0)
        assert fit.model(np.array([-1.0]))["point"][0] == pytest.approx(v / 6)
        y, j = fit(z)
        expect, deriv = numeric.slopes(lambda a, f=fit: f(a)[0], z)
        np.testing.assert_array_equal(y, expect)
        np.testing.assert_allclose(j, deriv, atol=1e-6, rtol=1e-6)
        with pytest.raises(ValueError):
            fit(np.array([-1.5]))
