"""A rejected activity checkpoint can be initial data, never a qualified model."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from scripts.feedback_paths import graph
from scripts.graph_release.locks import plain
from scripts.robust_transfer import activity, models, solver
from tests.test_protected_functions_routes import matched_problem


def example():
    p, _, parent = matched_problem()
    orig = graph.restore(p.data.brief, parent["model"])
    extra = (
        graph.Flow(("+z2",), "level", ("u1",), True),
        graph.Flow(("+y1",), "level", ("z2",), True),
        graph.Flow(("+y1",), "level", ("u2",), True),
    )
    raw = plain(asdict(graph.Model(("zero", "zero"), orig.flows + extra)))
    field = models.build(p.data.brief, raw, None)
    info = p.data.data.info["scale"]
    theta = [
        *parent["result"]["theta"],
        0.1,
        0.0,
        0.12 * info["load"] / info["position"],
    ]
    endpoint = solver.simulate(p.data, field, np.asarray(theta))
    assert endpoint["issues"] == ["contribution of z2"]
    offer = {
        "model": raw,
        "source": "u2",
        "receiver": "y1",
        "target": "y1",
        "drop": None,
        "gain_index": 7,
    }
    return p, parent, endpoint, offer


def test_delete_replay_and_refit_without_waiving_activity(tmp_path):
    p, parent, v, offer = example()
    blocked = {"audits": [{"issues": ["domain"]}, v], "result": None}
    assert activity.inactive(p.data, offer["model"], blocked) == (v, ("z2",))
    search = solver.Search(p, tmp_path, "audit", False)
    args = parent, [parent], "bad", offer, v, "z2"
    res = activity._trial(search, *args)
    assert res["seed"]["link"]["index"] == 5
    assert res["fixed"]["admissible"] and res["refit"]["admissible"]
    assert res["fixed"]["result"]["loss"] < 1e-7
    assert res == activity._trial(replace(search, verify=True), *args)
    assert activity.inactive(p.data, offer["model"], blocked | {"result": v}) == (
        None,
        (),
    )
    with pytest.raises(ValueError, match="reproducible"):
        activity.inactive(
            p.data, offer["model"], blocked | {"audits": [v | {"loss": 5}]}
        )


def test_removing_nominated_process_and_uncounted_skips_rejected():
    p, _, v, offer = example()
    with pytest.raises(ValueError, match="remove the new link"):
        activity.reduce_one(p, offer | {"gain_index": 6}, v, "z2")
    summary = activity.summarize(
        {
            "a": None,
            "b": {
                "slots": {
                    "x": {
                        "inactive": ["u"],
                        "failed": True,
                        "checks": [{"declined": "lost route"}],
                    }
                }
            },
        }
    )
    assert summary["counts"]["assignments"] == 2
    assert summary["counts"]["deletions"] == 1 and summary["declined"] == {
        "lost route": 1
    }


def test_observed_adapter_matches_prior_guard_and_accepts_last_latent_removal():
    from scripts.protected_functions import routes
    from scripts.robust_transfer.surgery import Seed
    from tests.test_robust_transfer_models import observed, one

    p, parent, v, offer = example()
    seed = activity.reduce_one(p, offer, v, "z2")
    f = models.build(p.data.brief, seed.model, None)
    result = solver.simulate(p.data, f, np.array(seed.theta))
    record = {
        "result": result,
        "review": models.review(p, seed.model, None, result),
        "reasons": [],
    }
    controls = [parent]
    test = activity.observed_guards(p.data, "y1", seed, record, controls)
    old = routes.graph_guards(
        p.data, offer | {"gain_index": 5, "model": seed.model}, record, controls
    )
    assert test == old and test["admissible"]
    assert (
        "inactive_added_route"
        in activity.observed_guards(p.data, "y2", seed, record, controls)["reasons"]
    )
    p = one()
    seed = Seed(
        observed(), [0.1, 0.1], None, link={"source": "u1", "target": "y1", "index": 0}
    )
    f = models.build(p.data.brief, seed.model, None)
    result = solver.simulate(p.data, f, np.array(seed.theta))
    point = activity.verdict(p, {"target": "y1"}, seed, result, [])
    assert point["deletion"]["active"] and point["deletion"]["gain"] == 0.1
    ctrl = point | {"slot": "protected"}
    assert (
        "insufficient_reduction"
        in activity.verdict(p, {"target": "y1"}, seed, result, [ctrl])["reasons"]
    )
