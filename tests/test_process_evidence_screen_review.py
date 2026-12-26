"""A failed fit costs the same slot, and an ineligible form cannot win."""

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.process_evidence import screen_review as review


def fixture():
    forms, ledger = {}, {}
    for j in range(3):
        readout = {"drive": str(j)}
        code = ids.content_hash(readout)
        seeds = [[j], [j + 1]]
        ledger[code] = {"old": j, "spec": readout, "starts": ids.content_hash(seeds)}
        entries = [
            {"start": 0, "calls": 5, "issues": ["infeasible"]},
            {
                "start": 1,
                "calls": j,
                "issues": [],
                "nmse": 3 - j,
                "recovery": "consistent",
                "absolute": 3,
                "controlled": 3,
                "joint": 3,
                "pairs": 3,
                "process": "unresolved",
            },
        ]
        arm = {
            "starts": entries,
            "best_start": 1,
            "nmse": 3 - j,
            "rank": 3 - j,
            "qualified": 1,
        }
        forms[code] = {
            "key": code,
            "readout": readout,
            "seeds": seeds,
            "screen": j,
            "invitation": j + 1,
            "nominees": ["a", "b"] if j == 0 else None,
            "free": arm,
            "restriction": "unavailable",
        }
    a, b, c = list(forms)
    group = {
        "ledger": ledger,
        "source": "u",
        "target": "y",
        "slots": 1,
        "original": [a, b, c],
        "pooled": [c, b, a],
        "separate": [b, c, a],
    }
    return group, forms


def test_all_attempts_and_unavailable_restriction():
    g, f = fixture()
    answer = review.compare(g, f, 5)["outcomes"]
    assert answer["free"]["full"]["attempts"] == 6
    assert answer["free"]["full"]["eligible"] == 3
    assert answer["free"]["full"]["calls"] == 18
    assert answer["fixed"]["full"]["selected"] is None
    assert answer["fixed"]["full"]["attempts"] == 0
    assert [
        answer["free"]["shortlists"][k]["selected"]["nmse"] for k in review.ORDERS
    ] == [3, 1, 2]
    a = f[g["original"][0]]["free"]
    a["starts"][1]["issues"] = ["infeasible"]
    a.update(best_start=None, qualified=0, nmse=None, rank=None)
    original = review.compare(g, f, 5)["outcomes"]["free"]["shortlists"]["original"]
    assert original["selected"] is None and original["attempts"] == 2


def test_reject_changed_order_cost_start_or_fit():
    g, f = fixture()
    with pytest.raises(ValueError, match="budget"):
        review.compare(g, f, 4)
    one = f[g["pooled"][0]]
    one["seeds"].reverse()
    with pytest.raises(ValueError, match="starting"):
        review.compare(g, f, 5)
    one["seeds"].reverse()
    one["free"]["rank"] = 3
    with pytest.raises(ValueError, match="order"):
        review.compare(g, f, 5)
    one["free"]["rank"] = 1
    one["free"]["nmse"] = 0
    with pytest.raises(ValueError, match="score"):
        review.compare(g, f, 5)
    g["pooled"][1] = g["pooled"][0]
    with pytest.raises(ValueError, match="collection"):
        review.compare(g, f, 5)


def test_sealed_replay_and_no_new_tasks(tmp_path):
    g, f = fixture()
    a, b = tmp_path / "original", tmp_path / "expanded"
    source = {
        "public": "p",
        "free": "t",
        "clean": True,
        "training_only": True,
        "budget": 5,
    }
    method = ids.write(b / "plan.json", {"method": {"source": source}})[ids.DIGEST]
    plan = ids.write(a / "plan.json", {"public": "p", "training": "t"})[ids.DIGEST]
    rank = ids.write(
        a / "tasks" / "trial" / "ranking.json",
        {"plan": plan, "binding": "q", "groups": [g]},
    )[ids.DIGEST]
    index = ids.write(a / "manifest.json", {"tasks": {"trial": rank}, "plan": plan})[
        ids.DIGEST
    ]
    record = {"inventory": {"binding": "q"}, "roles": {"u-y": {"forms": f}}}
    seal = ids.write(b / "summary.json", {"plan": method, "tasks": {"trial": record}})[
        ids.DIGEST
    ]
    rep = review.run(a, index, b, seal)
    assert review.run(a, index, b, seal) == rep
    assert ids.read(a / "comparison.json", rep)["training"] == "t"
    with pytest.raises(ValueError, match="commitment"):
        review.run(a, index, b, rep)
    other = tmp_path / "other"
    ids.write(other / "plan.json", {"method": {"source": source}})
    altered = ids.write(
        other / "summary.json", {"plan": method, "tasks": {"other": record}}
    )[ids.DIGEST]
    with pytest.raises(ValueError, match="Different"):
        review.run(a, index, other, altered)
