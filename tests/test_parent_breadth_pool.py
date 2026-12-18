"""Nested initialization, structural routing and training isolation."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import parent_breadth_pool as breadth
from tests.test_candidate_fitting import _case
from tests.test_joint_construction import _plan


def _incomplete(spec):
    seed = deepcopy(spec)
    seed["graph"]["sources"]["y"].remove("u")
    seed["formula"]["equations"]["y"] = "a*d+c*v"
    del seed["formula"]["parameters"]["b"]
    return seed


def test_keep_tentative_and_repair_seed_before_repeating_graph(monkeypatch):
    c, spec, rows = _case()
    plan = _plan(c, rows)
    seed = _incomplete(spec)
    other, tentative, restart = [deepcopy(spec) for _ in range(3)]
    other["formula"]["equations"]["y"] += "+d"
    tentative["formula"]["equations"]["y"] += "+u"
    restart["formula"]["parameters"]["b"] += 2
    widths = []

    def generate(request, train, width):
        assert request == plan and train == rows
        widths.append(width)
        candidates = [spec, *([] if width == 2 else [restart, other, seed]), tentative]
        return {
            "candidates": candidates,
            "provenance": [
                {
                    "origin": "tentative_response" if s is tentative else "common",
                    "spec_sha256": content_hash(s),
                }
                for s in candidates
            ],
        }

    monkeypatch.setattr(breadth.joint_construction, "generate", generate)
    monkeypatch.setattr(
        breadth.engine.candidate_fitting, "fit_candidate", lambda *_: pytest.fail("fit")
    )
    pool, previous = breadth._pool(plan, rows, {})
    assert widths == [2, 24]
    assert previous == [content_hash(spec), content_hash(tentative)]
    assert [s["spec"] for s in pool] == [spec, tentative, seed, other]
    assert pool[1]["origin"] == "tentative_response"
    assert len({r["structure"] for r in pool}) == 4
    assert pool[0]["variants"] == [{"name": "original", "spec": spec}]
    route = pool[2]
    assert route["missing_inputs"] == ["u"] and route["screen"] == "repairable"
    (edit,) = route["variants"]
    assert edit["name"] == "direct"
    assert seed == _incomplete(spec)
    assert not any(breadth._gaps(plan, edit["spec"], rows).values())
    assert not route["preflight"]["reasons"]
    assert route["repair"]["driver"] == "u"


def test_blocked_input_and_incomplete_repair_cannot_enter_solver():
    c, spec, rows = _case()
    plan = _plan(c, rows)
    blocked = breadth._route(plan, spec, rows, {"u": "no_match"})
    assert blocked["screen"] == "insufficient_input_evidence"
    assert not blocked["variants"]
    forbidden = c | {"forbidden_inputs": ["v"]}
    banned = breadth._route(plan | {"original": forbidden}, spec, rows, {})
    assert banned["screen"] == "impossible" and banned["forbidden"] == ["v"]
    assert not banned["variants"]
    # A missing input can be added, but a second mandatory path still fails.
    demand = c | {"required_paths": [{"source": "z", "target": "y", "kind": "path"}]}
    pending = breadth._route(plan | {"original": demand}, _incomplete(spec), rows, {})
    assert pending["screen"] == "repair_pending" and not pending["variants"]
    assert pending["missing_paths"][0]["source"] == "z"


def test_repaired_spec_can_reach_guarded_admission():
    c, spec, rows = _case()
    plan = _plan(c, rows)
    route = breadth._route(plan, _incomplete(spec), rows, {})
    repaired = route["variants"][0]["spec"]
    fit = breadth.engine.candidate_fitting.fit_candidate(
        c, repaired, rows, calls_per_start=90, guarded=True
    )
    assert 0 < fit["search_calls"] <= 180
    assert not breadth.engine.integrated_forecast.admit(c, rows, repaired, fit)
    assert not breadth.joint_construction.check(plan, repaired, rows, fit)


@pytest.mark.parametrize(
    "lower,reasons,status",
    [(0, [], "eligible"), (0.2, [], "impossible"), (0, ["gap"], "repair_pending")],
)
def test_pointwise_exclusion_alone_is_no_veto(monkeypatch, lower, reasons, status):
    c, spec, rows = _case()
    monkeypatch.setattr(
        breadth.common_construction,
        "preflight",
        lambda *_: {
            "reasons": reasons,
            "histories": {"post_initial_nmse_lower_bound": lower},
            "strict_pointwise_excluded": True,
        },
    )
    route = breadth._route(_plan(c, rows), spec, rows, {})
    assert route["preflight"]["pointwise_excluded"]
    assert route["screen"] == status
    assert bool(route["variants"]) == (status == "eligible")


def test_current_subset_only_and_record_shortfall(tmp_path, monkeypatch):
    c, spec, rows = _case()
    name = "phase_c_fixture"
    packet = tmp_path / name
    packet.mkdir()
    (packet / "proposer_prompt.txt").write_text("fixture")
    extra = rows[0] | {"trajectory_id": "train_extra", "targets": {"y": [3] * 4}}
    public = breadth.engine.intake.public

    def events(directory, split):
        assert directory == packet and split == "train"
        return [*rows, extra]

    def generate(_, train, width):
        assert train == rows
        return {
            "candidates": [spec],
            "provenance": [{"origin": "fixture", "spec_sha256": content_hash(spec)}],
        }

    monkeypatch.setattr(public, "PUBLIC", tmp_path)
    monkeypatch.setattr(public, "events", events)
    monkeypatch.setattr(breadth.engine.prose_reader, "incumbent", lambda *_: ("r", c))
    monkeypatch.setattr(breadth.joint_construction, "generate", generate)
    first = breadth.prepare(name, ["train_extra"])
    assert first["shortfall"] == 23 and first["train"] == rows
    extra["targets"]["y"][-1] += 200
    assert breadth.prepare(name, ["train_extra"]) == first
    with pytest.raises(ValueError, match="omitted"):
        breadth.prepare(name, ["test_1"])
    c["forbidden_inputs"] = ["u"]
    with pytest.raises(ValueError, match="Conflicting"):
        breadth.prepare(name, ["train_extra"])


def test_verify_old_parents_and_resume(tmp_path, monkeypatch):
    data = {"omitted": []}
    _, spec, _ = _case()
    source, root = tmp_path / "old", tmp_path / "audit"
    fold = source / "fixture/full"
    plan = sealed_write(
        fold / "plan.json",
        {
            "input": data,
            "policy": breadth.engine._policy(2, 90, guarded=True),
        },
    )
    intake = sealed_write(fold / "intake.json", {"plan": plan["artifact_sha256"]})
    sealed_write(
        fold / "roster.json",
        {"upstream": intake["artifact_sha256"], "result": {"candidates": [spec]}},
    )
    monkeypatch.setattr(
        breadth.joint,
        "plan",
        lambda **_: {"cases": {"fixture": {"splits": {"full": []}}}},
    )
    monkeypatch.setattr(breadth.engine, "_input", lambda *_: ("", [], data))
    record = {
        "data": data,
        "previous": [content_hash(spec)],
        "pool": [breadth.audit._identify(spec) | {"screen": "eligible"}],
        "shortfall": 23,
        "blockers": {},
    }
    monkeypatch.setattr(breadth, "prepare", lambda *_: record)
    result = breadth.run(root, source)
    assert result["cases"]["fixture/full"]["registered"] == record["previous"]
    with pytest.raises(ValueError, match="reproduce"):
        breadth._summarize("fixture", data, ["changed"])
    monkeypatch.setattr(breadth, "prepare", lambda *_: pytest.fail("regenerated"))
    assert breadth.run(root, source) == result
    (root / "fixture/full.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        breadth.run(root, source)
