"""Control experiment for the separate, post-lock forecast assessment."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_response_rehearsal as parents
from scripts import score_matched_revisions as audit
from tests.test_response_rehearsal import _example


@pytest.fixture
def panel(tmp_path, monkeypatch):
    tasks, rows = _example(tmp_path, monkeypatch, rare=True)
    monkeypatch.setattr(audit.study, "TASKS", tasks)
    source, root, out = [tmp_path / p for p in ("original", "matched", "scores")]
    old = parents.run(source, tasks=tasks, protected=True)
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "matched-revision-1",
            "source": old["artifact_sha256"],
            "labels": old["choices"],
            "policy": {"budget": 100},
            "implementation": {"fixture": "1"},
        },
    )
    pin = plan["artifact_sha256"]
    choices = {}
    for label, digest in old["choices"].items():
        prior = sealed_read(source / label / "choice.json")
        decision = sealed_write(
            root / label / "decision.json",
            {
                "plan": pin,
                "label": label,
                "source": digest,
                "omitted": prior["omitted"],
                "route": prior["route"],
                "arms": {
                    k: {"model": prior["model"], "changed": False} for k in audit.ARMS
                },
            },
        )
        choices[label] = decision["artifact_sha256"]
    sealed_write(root / "locked.json", {"plan": pin, "choices": choices})
    return source, root, out, rows


def test_forecast_replay_abstentions_pathway_review_and_resume(panel, monkeypatch):
    source, root, out, rows = panel
    reviews = []

    def review(packet, contract, spec, fit, train):
        assert packet.name == "phase_c_control"
        reviews.append(len(train))
        return {"status": "verified"}

    monkeypatch.setattr(audit.review, "audit", review)
    result = audit.run(source, root, out)
    assert sorted(reviews) == [9] * 9 + [12] * 3
    assert result["training_only"]
    case = result["cases"]["phase_c_control"]
    for arm in audit.ARMS:
        totals = result["aggregate"]["arms"][arm]
        assert totals["routes"] == {"abstain": 1, "original": 4}
        assert totals["reviews"] == {"verified": 4}
        assert totals["forecasted"] == 9 and totals["failed"] == 0
        assert totals["abstained"] == 3
        assert totals["nmse"] is None and totals["issued_nmse"] < 1e-12
        entry = case["arms"][arm]
        assert not entry["decision"]["passed"]
        assert entry["decision"]["issued"]["per_target"]["y"] < 1e-12
        assert entry["issued_landmarks"]["y"]["terminal_mae"] < 1e-6
    for pair in case["paired"].values():
        assert pair["expected"] == 12 and pair["paired"] == pair["unchanged"] == 9
        assert pair["per_target_delta_nmse"] == {"y": 0.0}

    monkeypatch.setattr(audit, "_evaluate", lambda *_: pytest.fail("duplicate replay"))
    assert result == audit.run(source, root, out)
    rows[0]["targets"]["y"][-1] += 0.25
    with pytest.raises(ValueError, match="training release"):
        audit.run(source, root, out)


def test_no_event_access_until_all_decisions_bound(panel, monkeypatch):
    source, root, out, _ = panel
    monkeypatch.setattr(
        audit.study.engine, "_input", lambda *_: pytest.fail("read before lock")
    )
    lockpath = root / "locked.json"
    lock = sealed_read(lockpath)
    lock.pop("artifact_sha256")
    label = sorted(lock["choices"])[-1]
    path = root / label / "decision.json"
    decision = sealed_read(path)
    decision.pop("artifact_sha256")
    lockpath.unlink()
    with pytest.raises(FileNotFoundError):
        audit.run(source, root, out)
    missing = {k: v for k, v in lock["choices"].items() if k != label}
    sealed_write(lockpath, lock | {"choices": missing})
    with pytest.raises(ValueError, match="training locks"):
        audit.run(source, root, out)
    for broken in (
        {"source": "unbound"},
        {"omitted": ["train_wrong"]},
        {"arms": {"baseline": decision["arms"]["baseline"]}},
    ):
        lockpath.unlink()
        path.unlink()
        changed = sealed_write(path, decision | broken)
        lock["choices"][label] = changed["artifact_sha256"]
        sealed_write(lockpath, lock)
        with pytest.raises(ValueError, match=r"Unbound|Missing arm"):
            audit.run(source, root, out)
    assert not out.exists()


def test_protect_comparator_fallback_and_scale(panel):
    source, root, _, _ = panel
    label = "phase_c_control/full"
    old = sealed_read(source / label / "choice.json")["model"]
    arms = sealed_read(root / label / "decision.json")["arms"]
    altered = deepcopy(old)
    altered.pop("artifact_sha256")
    altered["fit"]["scales"]["y"] *= 2
    altered["artifact_sha256"] = content_hash(altered)
    arms["revision"] = {"changed": True, "model": altered}
    with pytest.raises(ValueError, match="Incompatible"):
        audit._models(arms, old)
    arms["revision"] = {"changed": True, "model": old}
    with pytest.raises(ValueError, match="fallback"):
        audit._models(arms, old)
    arms["baseline"]["model"] = None
    with pytest.raises(ValueError, match="substituted"):
        audit._models(arms, old)
    with pytest.raises(ValueError, match="abstention"):
        audit._models(arms, None)


def test_pairing_excludes_failures_and_reports_coverage_loss():
    a = {
        "train_x": {"status": "forecast", "nmse": 1},
        "train_y": {"status": "forecast", "nmse": 4},
        "train_z": {"status": "forecast", "nmse": 8},
    }
    b = {
        "train_x": {"status": "forecast", "nmse": 2},
        "train_y": {"status": "forecast", "nmse": 2},
        "train_z": {"status": "failed"},
    }
    pair = audit._paired(a, b)
    assert pair["paired"] == 2 and pair["lost"] == ["train_z"]
    assert pair["mean_delta_nmse"] == -0.5
    assert pair["improved"] == pair["worsened"] == 1
    no_support = {k: {"status": "abstained"} for k in a}
    assert audit._paired(a, no_support)["mean_delta_nmse"] is None
    with pytest.raises(ValueError, match="ledgers"):
        audit._paired(a, {})


def test_forecast_failures_are_counted_without_substitution(panel, monkeypatch):
    source, root, out, _ = panel
    predict = audit.integrated_forecast.predict
    calls = []

    def forecast(model, signals):
        assert signals and all("targets" not in row for row in signals)
        calls.append(model["artifact_sha256"])
        if len(calls) == 7:
            raise ValueError("simulated failure on revised branch")
        return predict(model, signals)

    monkeypatch.setattr(audit.integrated_forecast, "predict", forecast)
    results = audit.run(source, root, out)["aggregate"]
    assert results["arms"]["revision"]["failed"] == 1
    assert results["arms"]["revision"]["abstained"] == 3
    pair = results["paired"]["revision_minus_baseline"]
    assert pair["paired"] == 8 and len(pair["lost"]) == 1
    assert len(calls) == 27
