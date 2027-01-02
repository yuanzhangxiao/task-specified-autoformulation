from copy import deepcopy
from dataclasses import asdict

import pytest

from scripts.discovery_llm import protocol as p
from scripts.graph_completion import offers
from scripts.graph_release import locks
from scripts.joint_admission import edits, fit, ledger, local
from scripts.robust_transfer.surgery import Seed


def test_seed_and_threshold_scoping_reconstructed_from_menu():
    a = edits.Attempt(
        offers.Offer("fixed", Seed({"roles": ["λ"]}, [0.8], None), 0.1), (), "a"
    )
    ref = fit.Reference(0.1, (0.2,), 0.3, 0.4)
    plan = {"method": "version", "design": "hashed", "limits": asdict(ref)}
    for loss in fit.LOSSES:
        row = locks.plain(asdict(a))
        key = local.stamps("version", "hashed", a, ref, loss)
        assert ledger.stamp(plan, row, loss) == key
        row["offer"]["seed"]["theta"][0] = 0.81
        assert ledger.stamp(plan, row, loss) != key


def test_unstable_counted_and_altered_result_not_accepted(tmp_path):
    w = {
        "slots": 1,
        "audits": 1,
        "calls": 28,
        "unstable": 8,
        "reviews": 0,
        "refinements": 2,
        "ablations": 0,
    }
    key = "legacy"
    run = {
        "plan": key,
        "status": "failed",
        "objective": "joint",
        "audits": [{"theta": [0.1]}],
        "work": {**w, "cap": 108},
    }
    seal = p.save(tmp_path / "attempts" / (key + ".json"), run)
    p.save(tmp_path / "attempts/times" / (key + ".json"), {"seconds": 1.1, "fit": seal})
    q = {
        "refinements": 2,
        "rejected": ["mesh"],
        "slot": "a.0",
        "result": {"theta": [0.1]},
        "source": "bend",
    }
    data = {
        "status": "failed",
        "objective": "joint",
        "work": w,
        "endpoints": [q],
        "slot": "a",
        "source": "bend",
        "receipt": seal,
    }
    known = {}
    assert ledger._check_run(tmp_path, key, data, known) == w
    assert ledger._check_run(tmp_path, key, data, known) == w and len(known) == 1
    assert not ledger._endpoint(q, False)["accepted"]
    with pytest.raises(ValueError):
        ledger._endpoint(q, True)
    bad = deepcopy(data)
    bad["endpoints"][0]["result"]["theta"][0] = 0.8
    with pytest.raises(ValueError):
        ledger._check_run(tmp_path, key, bad, known)
    with pytest.raises(ValueError):
        ledger._check_run(tmp_path, key, data | {"work": w | {"unstable": 0}}, known)
