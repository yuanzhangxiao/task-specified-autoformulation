"""No reversal of benefit and harm. Distinguish numerical and practical ties."""

import pytest

from scripts.interaction_evidence import metrics, transfer


def test_a_lower_loss_is_a_win_and_margins_are_explicit():
    a = metrics.contrast([0.09, 0.10000001, 0.11], [0.1] * 3)
    assert a["counts"] == [1, 0, 2]
    assert a["relative_05"] == [1, 1, 1]
    assert a["differences"] == pytest.approx([-0.01, 1e-8, 0.01])
    b = metrics.contrast([0.10000000001, 0], [0.1, 0])
    assert b["counts"] == [0, 2, 0]
    for trial in ([], [-1], [float("inf")], [1, 1]):
        with pytest.raises(ValueError):
            metrics.contrast(trial, [1])


def test_transfer_pairs_seeds_then_averages_by_equation():
    def batch(j):
        entry = {"exhaustive": {"training": 0.03, "fresh": 0.4}, "supports": 7}
        item = {
            "ideas": {
                k: {"match": {"match": j == 1}}
                for k in ["catalog", "surface", "reassigned"]
            },
            "arms": {"wide": entry, "three_shapes": entry},
            "round": j,
        }
        for k in item["ideas"]:
            for m in ("proposed", "combined", "arity"):
                item["arms"][k + "_" + m] = entry
        item["arms"]["surface_combined"] = {
            "exhaustive": {"training": 0.02, "fresh": 0.1 + j * 0.1},
            "supports": 8,
        }
        return item

    cases = [
        {
            "case": i,
            "oracle": {"fresh": 0},
            "rows": [batch(j) for j in range(len(transfer.SHIFTS))],
        }
        for i in range(transfer.N)
    ]
    check = metrics.summarize_transfer(cases, "exhaustive")
    main = check["contrasts"]["surface_combined/catalog_combined"]
    assert main["n"] == transfer.N
    assert main["delta"] == pytest.approx(-0.2)
    assert main["per_round"] == pytest.approx([-0.3, -0.2, -0.1])
    assert main["counts"] == [transfer.N, 0, 0]
    assert check["hits"]["surface"]["draws"] == transfer.N
    with pytest.raises(ValueError):
        metrics.summarize_transfer(cases[:-1], "exhaustive")
