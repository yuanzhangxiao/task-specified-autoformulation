from copy import deepcopy
from dataclasses import replace

import pytest

from scripts.graph_completion import offers, search, selector
from scripts.graph_release import locks
from scripts.information_revision import resolution
from scripts.joint_admission import edits, fit, local, policy, proof
from scripts.robust_transfer import backup, menu
from scripts.robust_transfer.surgery import Seed
from tests.test_graph_completion_numeric import artificial
from tests.test_guarded_completion_policy import control


def test_event_weighted_gate_excludes_missing_evidence_and_large_group_loss():
    def score(v, n=1):
        return {"events": [{"loss": v}] * n, "mean": v, "failed": 0}

    folds = []
    for i, v in enumerate((0.7, 0.8, 1.1)):
        count = 1 if i < 2 else 6
        scores = {
            local.label(loss, k): score(v, count)
            for loss in fit.LOSSES
            for k in edits.LIMITS
        }
        scores[offers.CONTROL] = score(1.0, count)
        scores["joint.fixed"] = score(0.5, count)
        scores["levels.fixed"] = score(0.9, count)
        folds.append({"scores": scores, "comparable": True})
    folds[0]["scores"]["joint.fixed"]["failed"] = 1
    cv, summary = policy.eligible(folds)
    assert cv == {"levels.fixed": 0.9}
    assert (
        summary["joint.exchange"]["wins"] == 2
        and summary["joint.exchange"]["score"] > 1.0
    )
    assert not policy.eligible(folds[:2])[0]
    del folds[-1]["scores"]["joint.fixed"]
    with pytest.raises(ValueError, match="families"):
        policy.eligible(folds)


def test_prior_certified_no_rerun_and_mismatched_support(tmp_path):
    problem, base = control()
    status, d = policy.trace.eligibility(
        policy.Intervals(problem.data), base["selected"]
    )
    record = {
        "action": status,
        "incumbent": policy.p.digest(base),
        "diagnosis": locks.plain(d.record()),
    }
    outcome, report = policy.compare(
        problem, tmp_path, record, "old", base, base, tmp_path, tmp_path, "new"
    )
    assert all(v is base for v in outcome.values()) and report["work"]["slots"] == 0
    assert report["action"] == "already_verified" and not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="support"):
        policy.gate(problem, record, base, base | {"supported": not base["supported"]})
    with pytest.raises(ValueError, match="diagnosis"):
        policy.gate(problem, record | {"action": "foreign"}, base, base)


def faulty():
    p, g, a = artificial(repeated=True)
    # The linear term breaks the sign proof while preserving the input obstruction.
    g = replace(g, flows=(*g.flows, offers.process("y1", ("z1",))))
    v = a["result"]["theta"]
    parent = Seed(offers.plain(g), [*v[:-1], 0.0003, v[-1]], None)
    result = resolution.at(p.data, parent, 1)
    assert not result["issues"]
    chosen = locks.plain(
        {
            "model": parent.model,
            "addition": None,
            "result": result,
            "review": resolution.review(p, parent, result),
        }
    )
    assert not proof.inspect(p.data, chosen)["verified"]
    base = {
        "selected": chosen,
        "primary": backup.name(chosen),
        "mode": "combined",
        "supported": menu.supported(p, chosen),
        "alternatives": [],
    }
    return p, base


def test_match_earlier_anchor_reverse_verify_and_no_cross_fold_start(
    tmp_path, monkeypatch
):
    problem, base = faulty()
    prepare = search._menu

    def small(*args):
        bank, info = prepare(*args)
        return {k: v[:1] if k == "square" else [] for k, v in bank.items()}, info

    monkeypatch.setattr(search, "_menu", small)
    monkeypatch.setattr(edits, "LIMITS", dict.fromkeys(edits.LIMITS, 1))
    before = tmp_path / "earlier"
    _, history = selector.compare(problem, base, before, tmp_path / "prior", "legacy")
    assert history["action"] == "complete"
    saved = deepcopy((history, base))

    def run(meta, verify=False):
        return policy.compare(
            problem,
            before,
            meta,
            "legacy",
            base,
            base,
            tmp_path / "now",
            tmp_path / "cache",
            "current",
            verify=verify,
        )

    services, report = run(history)
    assert (history, base) == saved
    assert run(history, True) == (services, report)
    assert report["action"] in {"declined", "qualified"}
    assert services["guarded"] == base
    assert 0 < report["work"]["slots"] <= 32
    for arm, model in services.items():
        if model != base:
            assert proof.inspect(problem.data, model["selected"])["verified"]
            assert model["selected"]["admissible"]
            assert arm != "fixed" or model["selected"]["source"] == "fixed"
    changed = deepcopy(history)
    changed["folds"].reverse()
    with pytest.raises(ValueError):
        run(changed, True)
