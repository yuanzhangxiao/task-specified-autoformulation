"""The opt-in transport cannot accept someone else's training or schedules."""

from pathlib import Path

import pytest

from scripts.boundary_portfolio import approve, choose, method, panel, release, single
from scripts.discovery_llm import protocol as p
from scripts.joint_admission import method as before
from tests.test_boundary_portfolio_approve import service
from tests.test_boundary_portfolio_derive import prior


def test_identity_render_and_separate_coverage():
    prob, point = prior()
    ans, review = approve.attempt(prob, service(prob, point))
    assert review["status"] == "certified"
    derived = ans["selected"]
    assert single.safety(prob.data, derived) == derived["boundary"]
    original = single.equations(prob.data, point)
    changed = single.equations(prob.data, derived)
    assert original[1:] == changed[1:]
    assert (
        changed[0]
        == original[0] + " + (" + format(derived["boundary"]["offset"], ".17g") + ")"
    )
    assert len(panel.labels([0, 1])) == 2 * len(choose.ARMS)
    assert method.version()["inherited"] == p.digest(before.version())


def test_foreign_inputs_fail_closed(tmp_path: Path):
    with pytest.raises(ValueError, match="identity"):
        panel.roster(tmp_path, tmp_path, "unknown", {})
    with pytest.raises(ValueError, match="disjoint"):
        panel.run(tmp_path, tmp_path, tmp_path, "bad")
    with pytest.raises(ValueError, match="release"):
        release.authorized(tmp_path, tmp_path, "not a digest")
    with pytest.raises(ValueError, match="workers"):
        release.forecasts(tmp_path, tmp_path, "x", workers=5)
