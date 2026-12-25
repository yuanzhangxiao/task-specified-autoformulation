"""The smallest positive expenditure preserves all ranks except the boundary."""

import json

import pytest

from scripts.probabilistic_assessment import registered, reserve
from scripts.probability_challenge import example, final_panel, transfer


def decision(x=0, z=0, a=(2, 2), b=(3, 3)):
    return {
        "alpha": 0.025,
        "dimensions": [a, b],
        "log_e_against_none": x,
        "log_e_against_no_history": z,
        "class_probabilities": {},
    }


def test_fixed_capacity_and_boundary():
    for i in [1, 3999, 4000]:
        for j in [1, 9, 10]:
            ranks = {"depth": 2, "rank": i, "history_rank": j}
            r = reserve.combine(ranks, decision(), 400)
            assert r["depth"] == (i < 4000) * (1 + int(j < 10))
            assert reserve.combine(ranks, decision(15, 7), 400)["depth"] == 2
            assert reserve.combine(ranks, decision(a=(0, 0)), 400)["depth"] == 2
    with pytest.raises(ValueError, match="Invalid reference"):
        reserve.combine({"depth": 1, "rank": 4001}, decision(), 400)


def test_extra_evidence_is_ordered():
    empty = {"depth": 0}
    assert reserve.combine(empty, decision(9, 20), 400)["depth"] == 0
    assert reserve.combine(empty, decision(13, 1), 400)["depth"] == 1
    assert reserve.combine(empty, decision(13, 7), 400)["depth"] == 2
    assert reserve.combine(empty, decision(4, 4, b=(0, 0)), 400)["depth"] == 2
    assert reserve.combine(empty, decision(13, 4, b=(5, 0)), 400)["depth"] == 2
    assert reserve.combine(empty, decision(a=(0, 0), b=(0, 0)), 400)["depth"] == 0


def test_switching_rule_after_viewing_a_fails(tmp_path):
    demo = tmp_path / "demo"
    example.run(demo)
    args = (demo / "design.json", tmp_path / "reserve")
    ab = registered.run("register", *args, rule="reserve")
    inputs = ab["registered"], demo / "a.json"
    with pytest.raises(ValueError):
        registered.run("issue", *args, *inputs, rule="likelihood")
    p = registered.run("issue", *args, *inputs, rule="reserve")
    q = registered.run(
        "assess", *args, *inputs, p["issued"], demo / "b.json", rule="reserve"
    )
    assert q["decision"]["survive"] == ["H"] and q["action"] == "propose_relaxation"


def test_end_to_end_receipts(tmp_path, monkeypatch):
    original = transfer.draws

    def tiny(seed):
        assert seed == final_panel.SEED
        return (
            d
            for d in original(45623, 1)
            if d.truth["family"] == "storage"
            and d.truth["regime"] in ("step", "pulse", "tied")
        )

    monkeypatch.setattr(transfer, "draws", tiny)
    run = final_panel.run
    first = run("issue", tmp_path)
    assert first["n"] == 9
    data = tmp_path / "public-experiment"
    assert not (data / "b.json").exists()
    second = run("assess", tmp_path, first["issue"])
    assert not (data / "truth.json").exists()
    last = run("score", tmp_path, second["assess"])
    assert last == run("score", tmp_path, second["assess"])
    q = json.loads((tmp_path / "summary.json").read_text())
    assert q["effect_difference"]["n"] == 4
    assert q["history_difference"]["n"] == 2
    assert q["all"]["reserve"]["n"] == 9
    with pytest.raises(ValueError, match="Changed release"):
        run("score", tmp_path, "wrong")
