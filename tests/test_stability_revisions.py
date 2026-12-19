"""Keep diagnostic-only deletion checks scoped to their locked inputs."""

import pytest

from scripts import stability_revisions as audit
from scripts import stability_warm as warm


def test_single_budget_survives_all_deletions_and_no_reselection(monkeypatch):
    cap = audit.POLICY["budget"]
    used = {
        "total_work": {"batches": cap["batches"] - 1},
        "arms": {"revision": {"changed": True}},
    }
    clock = {"total_cpu": 1}

    def extra(*args):
        for _ in range(2):
            audit.matched_budget._Rollout.run(None, [], 0)
        return {"status": "supported_locally"}

    monkeypatch.setattr(audit, "_diagnose", extra)
    r, _ = audit.measure({}, used, clock)
    assert r["status"] == "unresolved" and r["reason"] == "rollout_batch_limit"
    assert r["additional"]["batches"] == 1
    r, _ = audit.measure({}, used, clock, True)
    assert r["additional"]["batches"] == 2
    assert (
        audit.measure({}, used, {"total_cpu": cap["seconds"]})[0]["reason"]
        == "no budget"
    )
    used["arms"]["revision"]["changed"] = False
    assert audit.measure({}, used, clock)[0]["status"] == "no_revision"
    with pytest.raises(ValueError, match="budget"):
        audit.measure({}, used, {"total_cpu": cap["seconds"] + 1})


def test_every_target_must_hold_and_control_must_be_reliable():
    baseline = {"train_1": {"a": 0.4, "b": 0.1}, "train_2": {"a": 0.3, "b": 0.5}}
    after = {"train_1": {"a": 0.12, "b": 0.08}, "train_2": {"a": 0.01, "b": 0.5}}
    rows = {"control": baseline, "revision": after}
    shot = {
        "status": "nominated",
        "focus": "a",
        "scales": {"a": 1, "b": 1},
        "threshold": 0.02,
        "control": {"objective": 0.1, "violated_guards": 0},
        "revision": {"objective": 0.01, "violated_guards": 0},
    }

    def evaluate():
        return audit._check(rows, shot, sorted(baseline))

    assert evaluate()["status"] == "supported_locally"
    after["train_1"]["b"] = 0.12
    assert evaluate()["issues"] == ["output/b"]
    assert evaluate()["status"] == "unstable"
    shot["control"]["violated_guards"] = 1
    assert evaluate()["status"] == "unresolved"
    with pytest.raises(ValueError, match="Incomplete"):
        audit._check(rows, shot, ["train_2"])


def test_disjoint_pair_deletions_keep_required_inputs(monkeypatch):
    events = [f"train_{j}" for j in range(10)]
    p = {
        "events": events,
        "train": [{"trajectory_id": k} for k in events],
        "contract": {},
    }
    mandatory = [{"on": "train_1", "off": "train_2"}]

    def support(c, rows):
        return {
            "blockers": [] if "train_3" in {r["trajectory_id"] for r in rows} else ["u"]
        }

    monkeypatch.setattr(warm.probe.fit_contrasts, "opportunities", support)
    a, b = warm.deletions(p, mandatory)
    assert set(a["held"]).isdisjoint(b["held"])
    for row in (a, b):
        assert len(row["held"]) == 2
        assert {"train_1", "train_2", "train_3"} <= set(row["fit"])


def test_full_deletion_freeze_precedes_scoring(monkeypatch):
    events = [f"train_{j}" for j in range(8)]
    p = {
        "status": "ready",
        "numerical_agreement": True,
        "events": events,
        "train": [{"trajectory_id": k} for k in events],
        "report": {"contrasts": {"pairs": []}},
    }
    d = {
        "status": "challenger_supported",
        "arms": {a: {"model": {"spec": {}}} for a in audit.probe.ARMS},
        "details": {"focus": "a"},
    }
    calls = []

    def refit(p, s, fit, focus):
        calls.append(("fit", set(fit)))
        return {"status": "nominated", "fit": fit}

    def score(models, fit, held):
        calls.append(("score", {r["trajectory_id"] for r in held}))
        raise ArithmeticError("unreliable")

    monkeypatch.setattr(audit.probe, "refit", refit)
    monkeypatch.setattr(audit.probe, "score", score)
    record = audit._diagnose(p, d)
    assert record["status"] == "unresolved"
    assert [r[0] for r in calls] == ["fit", "fit", "score", "score"]
    for a, b in zip(calls[:2], calls[2:], strict=True):
        assert a[1].isdisjoint(b[1]) and a[1] | b[1] == set(events)


def test_resume_rejects_changed_lock_or_stale_timing(tmp_path):
    folder = tmp_path / "x" / "full"
    source = tmp_path / "source"
    label = "x/full"
    r = audit.sealed_write(
        folder / "result.json",
        {
            "label": label,
            "plan": "lock",
            "status": "no_revision",
            "additional": {},
            "previous": {},
        },
    )
    audit.sealed_write(folder / "times.json", {"result": r["artifact_sha256"]})
    assert (
        audit.job(source, source, tmp_path, label, "lock", {})["status"]
        == "no_revision"
    )
    with pytest.raises(ValueError, match="receipt"):
        audit.job(source, source, tmp_path, label, "changed", {})
    with pytest.raises(ValueError, match="separate"):
        audit.run(source, tmp_path, tmp_path / "copy", 1)
