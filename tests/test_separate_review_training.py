"""Training arithmetic and provenance, success, skipped jobs and bad receipts."""

from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import pytest

from scripts.discovery_llm import protocol as p
from scripts.graph_completion import study
from scripts.separate_protection import policy
from scripts.separate_review import ledger
from tests.test_separate_protection_admission import known


def fake(root: Path):
    problem, baseline, _ = known()
    home = root / "jobs/sample/s0"
    choices, details = policy.apply(problem, baseline, root / "attempts", "test")
    seal = p.save(
        home / "case.json",
        {
            "completion": details,
            "models": {
                k: study.save_model(home, k, v, False) for k, v in choices.items()
            },
            "inherited_work": {},
        },
    )
    charge = p.save(
        home / "work/study/complete.json",
        {
            "cpu_ns": 1300000000,
            "wall_ns": 1500000000,
            "interrupted": False,
        },
    )
    return {"decision": seal, "work": charge}, details


def test_recount_without_access_to_a_single_new_schedule(tmp_path):
    pins, info = fake(tmp_path)
    rows = defaultdict(list)
    for table, r in ledger.training_rows(tmp_path, "sample/s0", pins):
        rows[table].append(r)
    a = ledger.count(rows)
    assert a["assignment_cpu_seconds"] == 1.3
    assert a["logical"]["starts"] == 3 == a["unique"]["starts"]
    assert a["logical"]["audits"] == len(rows["points"])
    assert not a["arms"][policy.PRIMARY]["rejected_by_separate"]
    assert not a["arms"]["screen"]["rejected_by_separate"]
    assert any(a["arms"][k]["changed"] for k in policy.ARMS)
    pri = info["prior"]
    r = deepcopy(info["attempts"]["guided"]["endpoints"][0])
    r["values"][0] += 1
    with pytest.raises(ValueError):
        ledger.summarize_trial(pri, r)
    r = deepcopy(info["attempts"]["joint"]["endpoints"][0])
    r["separate"].append("event/999")
    with pytest.raises(ValueError):
        ledger.summarize_trial(pri, r)
    rows["work"].pop()
    with pytest.raises(ValueError):
        ledger.count(rows)


def test_avoid_duplicate_counts_for_a_single_veto_reason():
    rows = [
        {"reasons": ["event/1", "event/2", "time/3"]},
        {"reasons": ["time/3", "quiet_u1/4"]},
    ]
    assert ledger.veto_counts(rows, "reasons") == {"event": 1, "time": 2, "quiet_u1": 1}
