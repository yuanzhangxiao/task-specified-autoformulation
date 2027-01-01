"""Reproducibility and bounded selection on an independent synthetic control."""

import pytest

from scripts.discovery_llm import protocol as p
from scripts.information_revision import local, trial
from scripts.information_revision.archive import Parent
from scripts.robust_transfer import backup, menu, solver
from tests.test_protected_functions_routes import matched_problem


def test_local_factorial_strict_replay_and_semantics(tmp_path, monkeypatch):
    problem, _, parent = matched_problem()
    b = Parent(
        problem,
        {"trials": {}},
        [parent],
        parent,
        [
            {
                "source": "graph",
                "receipt": "demo",
                "initial": {"theta": parent["result"]["theta"]},
                "model": parent["model"],
                "addition": None,
            }
        ],
    )
    numeric = {"fitted": None}
    catalog = [parent]
    runner = solver.Search(problem, tmp_path / "base", "demo", False)
    panel = menu.calculate(runner, b.point, b.keep, compact_only=True)
    route = backup.package(problem, b.point, panel, "combined", catalog, numeric)
    home = tmp_path / "local"

    def run(verify):
        return local.matched(home, "demo", b, panel, numeric, route, verify=verify)

    result = run(False)
    assert result["action"] == "offer"

    summaries, effort = trial.summary(home, result)
    assert set(summaries) == set(local.ARMS)
    assert effort["slots"] <= 8

    def load(arm):
        folder = home / "arms" / arm
        d = p.load(folder / "decision.json", result["arms"][arm])
        assert 0 < d["work"]["slots"] <= 3
        assert 0 < d["work"]["calls"] <= 324 and d["work"]["audits"] <= 6
        m = p.load(folder / "model.json", d["model"])
        assert m["supported"]
        assert d["alternatives"] == backup.verify(m)
        assert d["evidence"]["declared"]["missing_pairs"] == 0
        return [
            p.load(folder / f"slot-{i}.json", pin) for i, pin in enumerate(d["slots"])
        ]

    receipts = {arm: load(arm) for arm in local.ARMS}
    for a, z in [("structural", "joint"), ("reference", "numerical")]:
        assert [v["seed"] for v in receipts[a]] == [v["seed"] for v in receipts[z]]
    assert [v["receipt"] for v in receipts["joint"]] == [
        v["receipt"] for v in receipts["joint_fine"]
    ]
    other = local.deploy_joint(tmp_path / "single", "demo", b, numeric, verify=False)
    choice = p.load(
        tmp_path / "single/arms/joint/decision.json", other["arms"]["joint"]
    )
    match = p.load(home / "arms/joint/decision.json", result["arms"]["joint"])
    assert choice["primary"] == match["primary"]

    def unexpected(*a, **kw):
        raise AssertionError("Optimizer called during replay")

    monkeypatch.setattr(solver, "run", unexpected)
    monkeypatch.setattr(local.recovery, "run", unexpected)
    assert run(True) == result == run(False)
    changed = home / "arms/joint/slot-0.json"
    changed.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        run(True)
