"""An issued curve must replay and must belong to the fitted model."""

from copy import deepcopy

import pytest

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_speed import score, train
from tests.test_graph_speed_fit import sample


def test_sealed_training_to_issuance(tmp_path, monkeypatch):
    g, rows, sd, _ = sample("cycle")
    optimize = train.fit.optimize
    monkeypatch.setattr(train.fit, "optimize", lambda *a: optimize(*a, budget=[(1, 3)]))
    d = train.revise(tmp_path, g, rows, sd, {}, None, "token")
    key = ("pair", "cycle")
    stamp = {"models": {"pair": {"cycle": content_hash(d)}}}
    requests = {"1": inputs(rows[0])}
    score._check(d, key, stamp)
    bundle = score.issue(g, d, requests)
    assert (
        bundle["requests"] == content_hash(requests)
        and bundle["methods"] == d["methods"]
    )
    for z in bundle["attempts"]["1"].values():
        assert z["gap"] < 1e-4
        assert z["predicted"]["r"][0] == requests["1"]["initial"]["r"]
    other = deepcopy(d)
    other["screen"]["sites"].pop()
    with pytest.raises(ValueError, match="decision"):
        score._check(other, key, stamp)
    with pytest.raises(ValueError, match="sites"):
        score.issue(g, other, requests)
    d["attempts"]["parent"]["parent"] = "changed"
    with pytest.raises(ValueError, match="endpoint"):
        score.issue(g, d, requests)
