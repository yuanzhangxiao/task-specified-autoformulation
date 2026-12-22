"""Synthetic training-only location and argument recovery controls."""

import casadi as ca
import numpy as np
import pytest

from scripts.coupled_revision import numeric, placement, rank, system
from scripts.shape_screen import flow


def training(names=("latent", "height", "input", "distractor"), scale=1.0):
    x, u, p, e = [ca.SX.sym(k, n) for k, n in zip("xupe", [2, 2, 1, 2], strict=True)]
    core = ca.Function(
        "cascade",
        [x, u, p, e],
        [
            ca.vertcat(-x[0] + p[0] * u[0] + e[0], x[0] - 0.25 * x[1] + e[1]),
            x[1] * scale,
            ca.vertcat(x, u),
        ],
    )
    t = np.linspace(0, 6, 61)
    schedules = [
        flow.Schedule(
            np.zeros(2), np.column_stack([np.sin(t * freq), np.sin(t * 2)]), np.diff(t)
        )
        for freq in (0.5, 1.0, 1.5, 2.5)
    ]
    a, b, c, d = names
    law = flow.Law(
        core,
        list(names),
        [b],
        [flow.Port(a, (a, c), (a,), "rate"), flow.Port(b, (b, d), (b,), "rate")],
        np.ones(1),
        [0],
        schedules,
    )
    team = system.System(law, np.array([0.0]), np.array([2.0]))
    m = team.initial()
    term = {
        "operation": "tanh(T)",
        "port": 0,
        "template": "A*Y",
        "settings": [3.0],
        "axes": [[0, 0.0, 1.0], [2, 0.0, 1.0]],
        "radius": 1.0,
    }
    amended = {"point": [1.0, 0.4], "terms": [term]}
    y = numeric.replay(team, amended, 4).y
    rows = [
        {
            "time": t.tolist(),
            "trajectory_id": f"train_{i}",
            "targets": {b: z[:, 0].tolist()},
        }
        for i, z in enumerate(np.split(y, 4))
    ]
    return team, m, rows, np.std(y, axis=0)


def select(args):
    team, m, rows, sd = args
    prof = placement.profile(team, m, 2, rows, sd, [])
    site, info = placement.select(team, m, 2, prof, [])
    return site, info


@pytest.mark.parametrize(
    "names,scale", [(("z", "h", "u", "w"), 1.0), (("n7", "x3", "n0", "t1"), 0.001)]
)
def test_upstream_placement_renaming_scaling_and_safe_competition(names, scale):
    site, info = select(training(names, scale))
    assert info["ask"] and site.port == 0 and site.axes[1][0] == 2
    proposals = ["sin(T)", "T/(1+T**2)", "__import__('os')", "sqrt(T**2)"]
    pool, summary = rank.pool(site, [], proposals)
    assert [r["status"] for r in summary[-4:]] == [
        "duplicate_operation",
        "shortlisted",
        "invalid_operation",
        "no_safe_informative_setting",
    ]
    bank = rank.allocate(pool, include_lm=False)
    hybrid = rank.match(rank.allocate(pool, include_lm=True), bank)
    assert len(bank) == len(hybrid) == 3
    assert bank[0]["term"]["operation"] == "tanh(T)"
    assert bank[0]["score"] > 0.999
    assert bank[0]["term"]["template"] == "A*Y"
    assert all(
        a == b or b["term"]["source"] == "20b"
        for a, b in zip(bank, hybrid, strict=True)
    )


def test_exact_parent_has_no_revision_trigger():
    team, m, rows, sd = training()
    data = numeric.replay(team, m, 2)
    for row, y in zip(rows, np.split(data.y, 4), strict=True):
        row["targets"]["height"] = y[:, 0].tolist()
    site, info = select((team, m, rows, sd))
    assert not site and not info["ask"]


def test_budget_and_placement_match():
    assert placement.block([0, 1], [], 0, None) == [0, 1]
    assert len(placement.block(list(range(30)), [29], 2, 30)) == 7
    assert rank.match(["c", "new", "a"], ["a", "b", "c"]) == ["a", "new", "c"]
