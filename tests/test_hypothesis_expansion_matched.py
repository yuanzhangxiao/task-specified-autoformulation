"""Matched denominators, severe failures, nonindependent re-pairing and timing."""

import pytest

from scripts.hypothesis_expansion import competition, matched
from scripts.latent_predictions import signatures


def block():
    a, b = [signatures.signature(k) for k in ("single", "serial")]
    c = a | {"onset": "jump"}
    out = []
    for seed in [102, 103, 104]:
        for arm, pair in zip(
            competition.CONDITIONS,
            (
                {"A": a, "B": b},
                {"A": a, "B": a} if seed == 102 else {},
                {"B": c} if seed == 102 else {"A": b, "B": a},
            ),
            strict=True,
        ):
            out.append(
                {
                    "arm": arm,
                    "mode": "direct",
                    "seed": seed,
                    "role": "r",
                    "pair": pair,
                    "status": "valid" if len(pair) == 2 else "truncated",
                    **matched.result(pair),
                }
            )
    return out


def test_match_with_missing_slots_and_explicit_disagreement():
    rows = block()
    assert matched.paired(rows, "two")["all"]["distinct"]["wins"] == 3
    assert matched.paired(rows, "two")["complete"]["distinct"]["wins"] == 1
    assert matched.paired(rows, "independent")["all"]["distinct"]["ties"] == 2
    summary = matched.tally([r for r in rows if r["arm"] == "competing"])
    assert summary["distinct"] == 3 and summary["unique_pairs"] == 1
    assert matched.crossed(rows)["n"] == 6
    assert matched.crossed(rows)["complete"] == 0
    with pytest.raises(ValueError):
        matched.paired(rows[1:], "two")


def test_training_prefers_b_while_validation_favors_a():
    v = block()[0]

    def table(a, b):
        return {
            k: {"nmse": y, "warnings": []} for k, y in [("single", a), ("serial", b)]
        }

    panel = {
        "metrics": {"train": table(1.0, 0.2), "val": table(0.1, 0.7)},
        "tests": {
            v["verdict"]["tag"]: {
                "train": {"issue": None, "match": "neither"},
                "val": {"issue": None, "match": "right"},
            }
        },
    }
    out = matched.graph_trials([v, v], {"k": "r"}, {"k": panel})
    assert out["unique_measurements"] == 1 and out["first"] == out["either"] == 2
    assert out["select"]["val"]["practical"] == {"higher": 2}
    assert out["select"]["train"]["raw"] == {"lower": 2}
    assert out["assess"]["train"]["exclusive"] == 0
    assert out["assess"]["val"]["exclusive"] == 1
