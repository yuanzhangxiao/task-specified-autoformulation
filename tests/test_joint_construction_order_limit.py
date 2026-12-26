"""Adversarial and exhaustive checks on the order-preservation relaxation."""

from dataclasses import replace
from fractions import Fraction
from itertools import product

import pytest

from scripts.feedback_paths.graph import Flow, Model
from scripts.joint_construction import bounds, order_limit
from tests.test_feedback_paths_campaign import brief
from tests.test_joint_construction_bounds import rows


def exhaustive(ties, lower):
    """Enumerate every consecutive partition and take the exact best error."""
    loss = []
    for cuts in product([False, True], repeat=len(ties) - 1):
        sets = [[]]
        for vals, cut in zip(ties, (*cuts, False), strict=True):
            sets[-1].extend(vals)
            if cut:
                sets.append([])
        means = [Fraction(sum(v), len(v)) for v in sets]
        if lower is not None:
            means = [max(u, lower) for u in means]
        if sorted(means) == means:
            loss.append(
                sum(
                    (z - x) ** 2
                    for vals, z in zip(sets, means, strict=True)
                    for x in vals
                )
            )
    return min(loss)


def test_order_projection_matches_all_consecutive_partitions():
    for x in product((-2, 1, 3), repeat=4):
        for ties in ([[v] for v in x], [x[:1], x[1:3], x[3:]]):
            for lo in [None, 0, 2]:
                assert order_limit.residual(ties, lo) == exhaustive(ties, lo)
    with pytest.raises(ValueError):
        order_limit.residual([[]])


def test_three_trajectories_and_shared_values_not_summed_in_pairs():
    data = rows()
    data.append({**data[0], "targets": {"position": [3, 0, 4, 1]}})
    cost = order_limit.target_floor(data, "position", 1.0, 1)
    # At t=1, (3,2,0) projects to (5/3,5/3,5/3). At t=3 the projection is flat.
    assert cost.ordered == Fraction(16, 27)
    assert not cost.identical
    data[1]["targets"]["position"][0] = 1
    equal = order_limit.target_floor(data, "position", 1.0, 1)
    assert equal.identical == Fraction(5, 18)
    assert equal.ordered >= equal.identical


def test_common_forcing_prefix_never_rejoins_after_change():
    data = rows()
    data[0]["inputs"]["drive"][2] = 1.000000000001
    assert list(order_limit.partitions(data, "position")) == [(1, [0, 1])]
    assert order_limit.target_floor(data, "position", 1.0, 1).ordered == Fraction(1, 12)
    data[1]["covariates"]["bias"] = 0.0
    data[0]["covariates"]["bias"] = 1.0
    assert list(order_limit.partitions(data, "position")) == []
    data[0]["time"] = [0, 2, 3, 4]
    with pytest.raises(ValueError, match="aligned"):
        list(order_limit.partitions(data, "position"))


def test_returning_path_changes_the_guarantee_but_self_interaction_does_not():
    b = brief()
    obs = bounds.observe(b, rows(), clean=True)
    f = order_limit.limits(b, rows(), {"position": 1.0}, clean=True)
    m = Model(
        ("signed",),
        (
            Flow(("+z1",), "level", ("u1",)),
            Flow(("+y1",), "level", ("z1",), True),
            Flow(("-y1",), "level", ("y1",)),
        ),
    )
    assert order_limit.lower_bound(m, obs, f) == Fraction(1, 12)
    coupled = replace(m, flows=(*m.flows, Flow(("-z1",), "level", ("y1",))))
    assert order_limit.lower_bound(coupled, obs, f) == 0
    monotone = Model(
        ("stock",), (Flow(("+z1",), "level", ("u1",)), Flow(("+y1",), "level", ("z1",)))
    )
    assert order_limit.lower_bound(monotone, obs, f) == max(
        f["y1"].ordered, f["y1"].rising
    )
    with pytest.raises(ValueError):
        order_limit.lower_bound(m, replace(obs, clean=False), f)
    with pytest.raises(ValueError):
        order_limit.limits(b, rows(), {"position": 1.0}, clean=False)
    unknown = replace(
        b,
        task=b.task.model_copy(
            update={"initialization": "shared_causal_initialization"}
        ),
    )
    with pytest.raises(ValueError):
        order_limit.limits(unknown, rows(), {"position": 1.0}, clean=True)


def test_unit_conversion_and_measured_feedback():
    from scripts.feedback_paths.public import Brief
    from tests.test_rivals_grammar import problem

    data = rows()
    for row in data:
        row["targets"]["second"] = [7, 8, 9, 1]
    requirements = [{"source": "drive", "target": "position", "kind": "delayed_path"}]
    b = Brief("", problem(["drive"], ["position", "second"], requirements, ["load"]))
    costs = order_limit.limits(b, data, {"position": 1, "second": 1}, clean=True)
    obs = bounds.observe(b, data, clean=True)
    assert costs["y1"].ordered == Fraction(1, 24)
    common = Model(
        ("signed",),
        (
            Flow(("+z1",), "level", ("u1",)),
            Flow(("+y1",), "level", ("y2",), True),
            Flow(("+y2",), "level", ("z1",), True),
        ),
    )
    assert order_limit.lower_bound(common, obs, costs) == Fraction(1, 24)
    cycle = replace(
        common, flows=(*common.flows, Flow(("+y2",), "level", ("y1",), True))
    )
    assert not order_limit.lower_bound(cycle, obs, costs)
    for item in data:
        key = "position"
        item["targets"][key] = [1.25 + 0.125 * x for x in item["targets"][key]]
    assert order_limit.target_floor(data, "position", 0.125, 2) == costs["y1"]
    data[1]["targets"]["second"][0] += 1
    assert order_limit.target_floor(data, "position", 0.125, 2).ordered == 0


def test_replay_uses_no_future_better_fit_in_running_band():
    from dataclasses import asdict
    from types import SimpleNamespace

    from scripts.graph_release import locks
    from scripts.joint_construction import tolerance_audit as audit

    b = brief()
    data = rows()
    obs = bounds.observe(b, data, clean=True)
    costs = order_limit.limits(b, data, {"position": 1.0}, clean=True)
    lag = Model(
        ("signed",),
        (Flow(("+z1",), "level", ("u1",)), Flow(("+y1",), "level", ("z1",), True)),
    )
    feedback = replace(lag, flows=(*lag.flows, Flow(("-z1",), "level", ("y1",))))
    keys = ["a", "b", "c"]
    task = SimpleNamespace(
        brief=b,
        rosters={"one": keys},
        records={
            k: {
                "option": {"model": locks.plain(asdict(model))},
                "result": {"work": {"local": 2, "rollout": 1}},
            }
            for k, model in zip(keys, [lag, feedback, lag], strict=True)
        },
    )
    ledger = {
        "models": {"a": {"loss": 0.50}, "b": {"loss": 0.001}, "c": {"loss": 0.10}},
        "groups": {"one": {"qualified": keys, "band": ["b"], "supported": ["b"]}},
    }
    receipts = audit.audit_arm(task, "one", ledger, obs, costs)
    assert [r["outside_running_band"] for r in receipts] == [False, False, True]
    assert [r["outside_final_band"] for r in receipts] == [True, False, True]
    assert audit.summarize(receipts)["one"]["outside_running_evaluations"] == 3
    assert not audit.outside(Fraction(0.01), 0.01)
    assert not audit.outside(Fraction(0.1), None)
    ledger["models"]["a+"] = {"loss": 0.01}
    with pytest.raises(ValueError, match="beats"):
        audit.audit_arm(task, "one", ledger, obs, costs)
