"""Fitting API, eligibility boundaries and public-only complement isolation."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_complements as panel
from scripts import orion_fitting as api
from scripts import orion_panel as comparison
from scripts import orion_recovery as rescue
from scripts import orion_training as training
from tests.test_candidate_fitting import _case
from tests.test_matched_locks import _publish
from tests.test_response_rehearsal import _example


def _fail(*args, **kwargs):
    pytest.fail("Unexpected input read, construction or fitting")


def _custom(monkeypatch):
    c, spec, train = _case()
    monkeypatch.setattr(
        training.joint.prose_reader, "incumbent", lambda *_: ("fixture", c)
    )
    monkeypatch.setattr(training.joint, "_input", _fail)
    monkeypatch.setattr(training.joint.intake.public, "events", _fail)

    def constructor(responses, rows, limit):
        assert responses["original"] == c and rows == train and limit == 1
        return {
            "candidates": [spec],
            "provenance": [{"origin": "fixture", "spec_sha256": content_hash(spec)}],
        }

    return train, constructor


def test_constructor_receipts_and_deterministic_resume(tmp_path, monkeypatch):
    train, ctor = _custom(monkeypatch)
    copy = deepcopy(train)
    out = api.fit_public(
        tmp_path, "unseen", train, parents=1, constructor=ctor, constructor_id="fixture"
    )
    assert out["route"] == "original" and out["model"] == out["baseline"]["model"]
    assert out["work"]["search_calls"] and out["work"]["recovery"]["arms"] == 0
    assert out["model"]["fit"]["parameters"]["b"] == pytest.approx(2, abs=1e-4)
    assert sealed_read(tmp_path / "choice.json") == out
    assert train == copy
    monkeypatch.setattr(training.joint.candidate_fitting, "fit_candidate", _fail)
    assert out == api.fit_public(
        tmp_path,
        "unseen",
        train[::-1],
        parents=1,
        constructor=_fail,
        constructor_id="fixture",
    )
    with pytest.raises(ValueError, match="frozen"):
        api.fit_public(
            tmp_path,
            "unseen",
            train,
            parents=1,
            constructor=_fail,
            constructor_id="other",
        )
    with pytest.raises(ValueError, match="frozen"):
        api.fit_public(
            tmp_path,
            "unseen",
            train,
            parents=1,
            constructor=_fail,
            constructor_id="fixture",
            recovery=False,
        )
    train[0]["targets"]["y"][2] += 1
    with pytest.raises(ValueError, match="frozen"):
        api.fit_public(
            tmp_path,
            "unseen",
            train,
            parents=1,
            constructor=_fail,
            constructor_id="fixture",
        )


@pytest.mark.parametrize(
    "issue", ["mutation", "pretrained", "binding", "syntax", "limit"]
)
def test_invalid_constructor_cannot_fit(tmp_path, monkeypatch, issue):
    train, ctor = _custom(monkeypatch)
    monkeypatch.setattr(training.joint.candidate_fitting, "fit_candidate", _fail)
    before = deepcopy(train)

    def invalid(responses, rows, limit):
        roster = ctor(responses, rows, limit)
        spec = roster["candidates"][0]
        if issue == "mutation":
            rows.clear()
        elif issue == "pretrained":
            spec["fit"] = {"parameters": {}}
        elif issue == "binding":
            roster["provenance"][0]["spec_sha256"] = "wrong"
        elif issue == "syntax":
            spec["formula"]["equations"]["y"] = "unregistered(u)"
            roster["provenance"][0]["spec_sha256"] = content_hash(spec)
        else:
            roster["candidates"] *= 2
        return roster

    with pytest.raises(ValueError):
        api.fit_public(
            tmp_path,
            "unseen",
            train,
            parents=1,
            constructor=invalid,
            constructor_id="fixture",
        )
    assert before == train
    assert not (tmp_path / "choice.json").exists()


def test_no_search_after_missing_comparison_or_unsupported_prose(tmp_path, monkeypatch):
    _, _, train = _case()
    result = api.fit_public(tmp_path / "unknown", "Unrecognized public prose", train)
    assert result["route"] == "abstain" and result["model"] is None
    assert result["reason"] == "unsupported_interpretation"
    train, _ = _custom(monkeypatch)
    monkeypatch.setattr(rescue, "_rare", _fail)
    result = api.fit_public(
        tmp_path / "without",
        "test",
        train[:2],
        constructor=_fail,
        constructor_id="none",
    )
    assert result["reason"] == "missing schedule evidence"
    assert result["work"]["search_calls"] == 0
    assert not result["comparisons"] and result["model"] is None


def test_explicit_empty_roster_and_invalid_inputs(tmp_path, monkeypatch):
    train, _ = _custom(monkeypatch)
    root = tmp_path / "empty"
    for rows in (
        [train[0]],
        train + train,
        [train[0] | {"trajectory_id": "val_1"}, *train[1:]],
    ):
        with pytest.raises(ValueError):
            api.fit_public(root, "unseen", rows)
    with pytest.raises(ValueError, match="constructor"):
        training.prepare(root, "unseen", train, constructor=_fail)
    assert not root.exists()
    result = api.fit_public(
        root,
        "unseen",
        train,
        constructor=lambda *_: {"candidates": [], "provenance": []},
        constructor_id="empty",
    )
    assert result["reason"] == "no_eligible_graph"
    assert result["route"] == "abstain"


def test_recovery_never_replaces_protected_success_or_domain_refusal(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(rescue, "_rare", _fail)
    monkeypatch.setattr(rescue, "_scalar", _fail)
    for route, reason in (
        ("original", None),
        ("warning", None),
        ("abstain", "sampled domain"),
    ):
        decision = {"artifact_sha256": "decision", "reason": "no_eligible_fit"}
        prior = {
            "artifact_sha256": "prior",
            "route": route,
            "reason": reason,
            "recovered": True,
        }
        assert rescue.recover(tmp_path, "pin", tmp_path, decision, prior, []) == (
            [],
            None,
        )


def test_rare_recovery_is_bound_to_graph_and_rechecks_winner(tmp_path):
    contract, spec, train = _case()
    folder = tmp_path / "joint"
    decision = {
        "intake": "intake",
        "branches": [{"parent": {"id": "p00", "spec_sha256": content_hash(spec)}}],
    }
    sealed_write(
        folder / "roster.json", {"upstream": "intake", "result": {"candidates": [spec]}}
    )
    arms = rescue._rare(tmp_path / "rare", "pin", folder, decision, contract, train)
    assert set(arms) == {"original", "memory-1"}
    audit, _ = rescue._compare(tmp_path, "rare", arms, None)
    work = rescue.work(tmp_path, [audit])
    assert work["arms"] == 2 and work["scan_points"] > 0 and work["optimizer_calls"] > 0
    assert arms == rescue._rare(
        tmp_path / "rare", "pin", folder, decision, contract, train
    )
    decision["branches"][0]["parent"]["spec_sha256"] = "invalid"
    with pytest.raises(ValueError, match="Parent"):
        rescue._menu(folder, decision, contract, train)


def test_fold_binding_and_complete_lock_before_scoring(tmp_path, monkeypatch):
    (name,), train = _example(tmp_path, monkeypatch, rare=True)
    directory, root = tmp_path / name, tmp_path / "run"
    _publish(directory / "train.json", train)
    manifest = panel.register(root, [directory], 2, 100)
    jobs = panel.jobs(root, [directory], manifest)
    assert len(jobs) == 5
    monkeypatch.setattr(training.joint.intake.public, "events", _fail)
    monkeypatch.setattr(training.joint, "_input", _fail)
    decisions = {}
    for job in jobs:
        text, rows = panel.inputs(job)
        assert text and not {r["trajectory_id"] for r in rows}.intersection(
            job[3]["hold"]
        )
        decisions[str(job[0].relative_to(root))] = panel._prepare(job)
    sealed_write(
        root / "joint.json",
        {"panel": manifest["artifact_sha256"], "decisions": decisions},
    )
    with pytest.raises(FileNotFoundError):
        comparison.score(root, [directory])
    assert not (root / "scores").exists()
    monkeypatch.setattr(training.joint.candidate_fitting, "fit_candidate", _fail)

    class Serial:
        def __init__(self, workers):
            assert workers == 1

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def map(self, fn, items):
            return map(fn, items)

    monkeypatch.setattr(comparison, "ProcessPoolExecutor", Serial)
    lock = comparison.lock(root, [directory])
    assert lock == comparison.lock(root, [directory])
    summary = comparison.score(root, [directory])
    assert summary == comparison.score(root, [directory])
    (case,) = summary["cases"].values()
    assert case["paired"]["paired"] == 9 and case["paired"]["expected"] == 12
    assert case["stats"]["recovery"]["nmse"] is None
    file = jobs[0][0] / "choice.json"
    file.write_text(
        file.read_text().replace('"training_only": true', '"training_only": false')
    )
    with pytest.raises(ValueError, match="digest"):
        comparison.score(root, [directory])
