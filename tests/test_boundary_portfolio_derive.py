"""Establish a genuine homogeneity obstruction without fitting the diagnostic."""

from dataclasses import replace

import pytest

from scripts.boundary_portfolio import derive
from scripts.feedback_paths import graph
from scripts.graph_completion import offers
from scripts.information_revision import resolution
from scripts.robust_transfer.surgery import Seed
from tests.test_graph_completion_numeric import artificial


def prior(delta=-1e-4, return_path=False):
    problem, base, old = artificial(repeated=True)
    flows = (*base.flows, offers.process("y1", ("z1",)))
    if return_path:
        flows = (*flows, offers.process("z1", ("y1",)))
    g = replace(base, flows=flows)
    theta = old["result"]["theta"]
    seed = Seed(
        offers.plain(g),
        [*theta[:-1], delta, *([0.001] if return_path else []), theta[-1]],
        None,
    )
    result = resolution.at(problem.data, seed, 1)
    assert not result["issues"]
    return problem, old | {
        "model": seed.model,
        "result": result,
        "review": resolution.review(problem, seed, result),
    }


def test_reconstruct_allows_tied_offset_and_no_other_change():
    p, pt = prior()
    assert derive.scope(p)
    f, b, cert = derive.build(p.data, pt)
    assert cert["verified"] and cert["maximum_sd"] < 0.01
    assert cert["offset"] == pytest.approx(1e-8 / (4 * pt["result"]["theta"][0]))
    assert b[-1] == pt["result"]["theta"][-1]
    raw = offers.plain(f.model)
    end = {
        "model": raw,
        "boundary": cert,
        "result": {"issues": [], "theta": b.tolist()},
    }
    assert derive.restore(p.data, end)[1].tolist() == b.tolist()
    end["result"]["theta"][-2] *= 1.01
    with pytest.raises(ValueError, match="analytic"):
        derive.restore(p.data, end)
    bad = replace(
        f.model, flows=(*f.model.flows[:-1], graph.Flow(("+y1",), "level", (), True))
    )
    with pytest.raises(ValueError, match="derived"):
        bad.validate(p.data.brief)
    with pytest.raises(ValueError, match="constant"):
        replace(f.model, flows=(*f.model.flows, f.model.flows[-1])).validate(
            p.data.brief
        )


def test_rejects_large_gap_or_return_to_driver():
    p, pt = prior(return_path=True)
    with pytest.raises(derive.Ineligible):
        derive.build(p.data, pt)
    p, pt = prior()
    theta = pt["result"]["theta"].copy()
    theta[-2] = 0.1
    with pytest.raises(derive.Ineligible, match="large_displacement"):
        derive.build(p.data, pt | {"result": pt["result"] | {"theta": theta}})
    with pytest.raises(derive.Ineligible, match="ordinary"):
        derive.build(p.data, pt | {"addition": {"a": 1}})
    assert not derive.scope(replace(p, context=replace(p.context, limits=(object(),))))
