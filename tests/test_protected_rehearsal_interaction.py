"""Check the combined arm against known trajectories, costs and corrupted inputs."""

from copy import deepcopy

import pytest

from scripts.protected_rehearsal import interaction, run
from tests.test_protected_rehearsal_review import export


def test_comparison_retains_branches_and_counts_equation_work_once(
    tmp_path, monkeypatch
):
    table, _, _ = export(tmp_path, monkeypatch)
    (name,) = table
    case = table[name]
    primary = deepcopy(case)
    late = [s for s in case["slots"] if s["tag"].startswith(("route", "focused"))]
    single = {
        "slots": late,
        "effort": run.budget(late),
        "report": case["reports"]["final"],
        "rule": case["models"]["final"],
        "outcome": case["recovery"]["outcome"],
        "metrics": {"agreement_sd": 0.0},
    }
    joint = single | {
        "start_rule": case["models"]["simple"],
        "recovery": case["recovery"],
        "effort": case["effort"],
    }
    summary = interaction.compare(table, {}, {name: single}, {name: joint})
    assert case == primary
    assert len(summary["arms"]) == 4
    for v in summary["arms"].values():
        assert v == summary["arms"]["primary"]
        assert v["effort"]["calls"] == sum(q["calls"] for q in case["slots"])
    assert summary["paired"]["numerical"]["n"] == 1
    assert summary["lost"] == summary["gained"] == 0
    assert summary["choices"][name]["diagnosis"]["category"] == "repaired"
    with pytest.raises(ValueError, match="Incomplete"):
        interaction.compare(table, {}, {name: single}, {})
    with pytest.raises(ValueError, match="simplification"):
        interaction.compare(
            table, {}, {name: single}, {name: joint | {"start_rule": None}}
        )
    with pytest.raises(ValueError, match="nomination"):
        interaction.compare(
            table, {}, {name: single}, {name: joint | {"recovery": {"focus": None}}}
        )
    bad = deepcopy(joint)
    bad["effort"]["route"]["calls"] += 1
    with pytest.raises(ValueError, match="differs"):
        interaction.compare(table, {}, {name: single}, {name: bad})
