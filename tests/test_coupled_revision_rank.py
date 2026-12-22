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


def _task():
    from scripts.coupled_revision import review

    team, m, rows, sd = training()
    for r, s in zip(rows, team.law.schedules, strict=True):
        r.update(
            inputs={"u": s.signals[:, 0].tolist(), "b": s.signals[:, 1].tolist()},
            covariates={},
            auxiliaries={},
        )
    record = {"domains": {"height": "unspecified"}, "measured_starts": ["height"]}
    return review.Study(
        team,
        rows,
        record,
        {"height": float(sd[0])},
        sd,
        [np.array(r["targets"]["height"])[:, None] for r in rows],
        np.split(numeric.replay(team, m, 8).y, 4),
    )


def test_controller_resumes_all_slots_and_charges_equal_budgets(tmp_path, monkeypatch):
    from scripts.coupled_revision import protocol, trial

    task = _task()

    def synthetic(study, _):
        grid = study.grid()
        base = study.team.initial()
        return {
            "grid": grid,
            "base": {"id": "origin", "model": base, "review": study.review(base, grid)},
        }

    monkeypatch.setattr(protocol, "initial", synthetic)

    def run():
        output = protocol.prepare(task, "", tmp_path, "key")
        ready = output["ready"]
        control = protocol.finish(task, tmp_path, "key", ready)
        combo = protocol.finish(
            task,
            tmp_path,
            "key",
            ready,
            hybrid=True,
            response=["T/(1+T**2)", "T**3", "abs(T)"] if output["packet"] else None,
        )
        orig, arms, _ = protocol.models(tmp_path, "key", ready, control, combo)
        assert all(len(v["slots"]) == 8 for v in arms.values())
        assert max(s["calls"] for v in arms.values() for s in v["slots"]) <= 36
        assert all(
            v["review"]["report"]["nmse"] <= orig["base"]["review"]["report"]["nmse"]
            for v in arms.values()
        )
        assert (
            arms["B"]["review"]["report"]["nmse"]
            < arms["A"]["review"]["report"]["nmse"]
        )
        assert all(
            name not in str(output["packet"])
            for name in ("height", "distractor", "train_000")
        )
        return arms

    first = run()
    history = (tmp_path / "timing.jsonl").read_text()
    monkeypatch.setattr(trial, "propose", lambda *a: pytest.fail("Repeated fit"))
    assert run() == first
    assert (tmp_path / "timing.jsonl").read_text() == history
    with pytest.raises(ValueError):
        protocol.prepare(task, "", tmp_path, "bad")


def test_new_misses_and_intervention_losses_cannot_be_hidden_by_better_mean():
    from copy import deepcopy

    from scripts.coupled_revision import review

    task = _task()
    report = task.review(task.team.initial(), task.grid())["report"]
    pair = {
        "off": "a",
        "on": "b",
        "start": 0,
        "driver": "x",
        "target": "height",
        "mandatory": True,
        "adequate": True,
        "informative": True,
        "sign_ok": True,
        "observed": 2.0,
        "predicted": 2.0,
    }
    report["contrasts"]["pairs"] = [pair]
    new = deepcopy(report)
    new["nmse"] *= 0.5
    new["repeated"].append(
        {
            "trajectory_id": "train_0",
            "target": "height",
            "kind": "peak",
            "index": 1,
            "error": -1.0,
        }
    )
    new["contrasts"]["pairs"][0]["predicted"] = 1.9
    reasons = review.lost(report, new)
    assert {"rare_amplitude/x/height", "new_signed_miss"} <= set(reasons)


def test_invalid_splits_and_unstable_improvements_fail_closed():
    from scripts.coupled_revision import review

    with pytest.raises(ValueError, match="training"):
        review.Study.make({}, [{"trajectory_id": "test_000"}], [{}])
    assert review.compare({"problems": ["nonfinite"]}, {}, {}) == ["nonfinite"]
    task = _task()
    q = task.review(task.team.initial(), task.grid())
    assert "no_stable_improvement" in review.compare(q, q, q)
