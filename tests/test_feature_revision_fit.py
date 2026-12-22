"""End-to-end numerical proposals respect public paths and the original budget."""

import numpy as np
import pytest

from scripts.coupled_revision import numeric
from scripts.feature_revision import fit, rank
from tests.test_protected_rehearsal_nominate import example


@pytest.mark.parametrize("kind", ["direct", "lag"])
def test_one_event_is_a_numerical_success_but_not_a_replicated_repair(kind):
    s, grid, proof, anchor, _ = example(kind)
    group = rank.screen(s, proof, grid, anchor)["groups"][0]
    check, coarse = fit.replay(s, anchor["model"], grid)
    settings = anchor | {"target": None}
    work = []
    for objective in fit.OBJECTIVES:
        record = fit.attempt(
            s, grid, settings, [check["report"]], coarse, group, "route", objective, "r"
        )
        work.append((record["coords"], record["steps"]))
        assert 0 < record["calls"] <= 36
        assert len(record["audits"]) <= 3
        if objective == "shape":
            assert any(
                not a["violations"] and a["gains"]["focal"] == 1
                for a in record["audits"]
            )
    assert work[0] == work[1]
    for mode in fit.MODES:
        local, model, _, coords, radii = fit.coordinates(s, anchor, group, mode)
        assert len(coords) == len(radii) and min(radii) > 0
        np.testing.assert_allclose(
            numeric.replay(local.team, model, 4).y,
            numeric.replay(s.team, anchor["model"], 4).y,
        )
    with pytest.raises(ValueError, match="second route"):
        fit.coordinates(s, anchor | {"route": {}}, group, "route")
    with pytest.raises(ValueError, match="mode"):
        fit.coordinates(s, anchor, group, "unlimited")
