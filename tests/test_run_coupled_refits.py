"""Exercise the graph-to-refit interface on a synthetic two-output system."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import feedback_windows
from scripts import check_coupled_refits as audit
from scripts import coupled_refit as solver
from scripts import protected_response as pr
from scripts import run_coupled_refits as runner
from tests.test_candidate_fitting import _case
from tests.test_feedback_probes import _Inline
from tests.test_feedback_probes import packet as packet

__all__ = ["packet"]


def _evidence(p):
    return feedback_windows.assess(
        p["report"], p["curves"], p["fit"]["scales"], train=p["train"]
    )


@pytest.fixture
def system():
    """The source gain is wrong. The downstream product h*k is already right."""
    c, s, train = _case()
    c["targets"].append("z")
    c["target_domains"]["z"] = "nonnegative"
    c["mode"] = "coupled"
    s["evidence"] = {"assignments": []}
    g = s["graph"]
    g["sources"]["z"] = ["u"]
    g["sources"]["y"].append("z")
    g["variable_types"]["z"] = "differential"
    g["initializers"]["z"] = {"mode": "observed_initial", "channel": "z"}
    f = s["formula"]
    f["equations"]["z"] = "k*u"
    f["equations"]["y"] += " + h*max(0,z-4)"
    f["parameters"] = {"a": 1.0, "b": 2.0, "c": 0.4, "h": 1.0, "k": 0.8}
    train[0]["inputs"]["d"][1] = 2.25
    train[0]["targets"]["y"] = [3, 4.625, 6.25, 7.25]
    train[2]["targets"]["y"] = [3, 5.5 + 0.8 / 6, 8.8, 10.6]
    for i, row in enumerate(train):
        row["targets"]["z"] = [4, 4.25, 4.5, 4.5] if i == 2 else [1 + 3 * i] * 4
    e = pr._engine(c, s, train, 3, 8)
    ref = pr.release._check(e, f["parameters"])
    curves = e.replay({"parameters": f["parameters"]})[1]["curves"]
    return {
        "contract": c,
        "spec": s,
        "train": train,
        "seed": 3,
        "fit": ref["fit"],
        "curves": curves,
        "report": ref,
        "restricted": ref,
        "original": ref,
        "status": "ready",
        "choice_sha256": "synthetic",
    }


def _feedback():
    return {
        "action": "continue_fitting",
        "training_only": True,
        "diagnostic_only": True,
        "change_locked_decision": False,
        "causal_attribution": False,
        "focus": {"target": "z"},
        "paths": {
            "substitutions": [
                {
                    "source": "z",
                    "target": "y",
                    "change_rmse": "higher_error",
                    "joint_review": True,
                }
            ]
        },
    }


def test_automatic_blocks_recover_compensation_and_resume(
    tmp_path, system, monkeypatch
):
    frozen = deepcopy(system)
    args = (
        tmp_path,
        "solver",
        system,
        system,
        _evidence(system),
        _feedback(),
        100,
        _Inline(),
    )
    result = runner._comparison(*args)
    assert system == frozen
    assert result["selection"]["blocks"]["term"] == ["h", "k"]
    window = {a["arm"]: a for a in result["comparisons"] if a["goal"] == "window"}
    assert set(window) == {"source", "term", "coupled"}
    for row in window["term"]["attempts"]:
        assert row["metrics"]["unexposed_nmse"] < 1e-18
        assert row["window_rmse"] < 1e-6
        assert row["shot"]["parameters"]["k"] == pytest.approx(0.5, abs=1e-5)
        assert row["shot"]["parameters"]["h"] == pytest.approx(1.6, abs=0.001)
    assert window["term"]["agreement"]
    assert result["window_rmse"] > 0.25
    # Correcting k alone damages y. No solver conclusion is needed to show it.
    engine = solver.refit_feedback.engine_for(system)
    bad = pr.release._check(engine, system["fit"]["parameters"] | {"k": 0.5})
    assert bad["per_target"]["y"] > 1e-5
    assert pr.release._losses(system["report"], bad)
    monkeypatch.setattr(solver, "optimize", lambda *_: pytest.fail("repeated search"))
    monkeypatch.setattr(audit, "_audit", lambda *_: pytest.fail("repeated replay"))
    assert runner._comparison(*args) == result
    with pytest.raises(ValueError, match="frozen artifact differs"):
        runner._comparison(*args[:-2], 101, _Inline())


def test_advice_receipt_and_unsupported_decision(packet, tmp_path):
    row = runner.run_feedback_probes.diagnose(
        packet, tmp_path, _Inline(), "version", 60
    )
    evidence, advice = runner._verify(tmp_path, packet, row)
    assert advice["action"] == "verify_refit"
    result = runner._comparison(
        tmp_path, "version", packet, packet, evidence, advice, 60, None
    )
    assert result["status"] == "withheld"
    assert not (tmp_path / "plan.json").exists()
    for damaged in [row | {"receipt": "wrong"}, row | {"feedback_action": "withhold"}]:
        with pytest.raises(ValueError, match="Unverified"):
            runner._verify(tmp_path, packet, damaged)
    with pytest.raises(ValueError, match="Unverified"):
        runner._verify(tmp_path, packet | {"choice_sha256": "different"}, row)


def test_incomplete_coverage_blocks_before_fitting(monkeypatch, tmp_path):
    from argparse import Namespace

    args = Namespace(feedback=tmp_path, source=tmp_path, workers=1, budget=10)
    monkeypatch.setattr(runner.load_feedback_fit, "labels", lambda _: ["a", "b"])
    sealed_write(
        tmp_path / "coverage.json",
        {"training_only": True, "changes_decisions": False, "rows": [{"label": "a"}]},
    )
    with pytest.raises(ValueError, match="coverage"):
        runner.run(args)


def test_expansion_is_separate_and_duplicate_terms_do_not_spend_twice():
    selection = {
        "blocks": {
            "source": ["q"],
            "receiver": ["r"],
            "term": ["q", "r"],
            "coupled": ["q", "r"],
        }
    }
    arms = list(runner._arms(selection, True))
    assert len(arms) == 6
    assert all(g != "window" for g, _, _ in arms)


def test_bad_coordinates_and_failed_starts_do_not_qualify(packet, tmp_path):
    evidence = _evidence(packet)
    initial = packet["fit"]["parameters"]
    shots = [
        solver.optimize(
            solver.BlockSearch(packet, packet, evidence, ["k"], "window", 2), i
        )
        for i in (0, 1)
    ]
    args = (tmp_path, "pin", packet, packet, evidence, "window", "test", ["k"], 2)
    with pytest.raises(ValueError, match="two starts"):
        audit.inspect((*args, shots[:1]))
    bad = deepcopy(shots)
    bad[1]["initial"]["a"] += 0.0001
    with pytest.raises(ValueError, match="outside"):
        audit.inspect((*args, bad))
    a = audit.inspect((*args, shots))
    assert not a["agreement"]
    assert a == sealed_read(tmp_path / "window-test-replay.json")["result"]
    with pytest.raises(ValueError, match="terminal"):
        audit._validate(shots[0] | {"terminal_matches": True}, ["k"], 2, initial, 0)
    with pytest.raises(ValueError, match="Upstream"):
        audit.inspect((*args, shots[::-1]))


def test_interior_phase_reserve_cannot_exclude_an_already_admitted_fit():
    reserve = solver.intervention_guards.RESERVE
    limit = 5e-6
    reserved = limit * (1 - reserve)
    assert solver._phase_cap(reserved, limit / 2) == reserved
    used = limit * (1 - reserve / 4)
    assert used < solver._phase_cap(reserved, used) < limit
    assert solver._phase_cap(reserved, limit * 1.01) == pytest.approx(limit, abs=1e-16)


def test_two_start_range_never_promotes_a_lucky_start():
    def row(arm, values):
        return {
            "goal": "window",
            "arm": arm,
            "agreement": True,
            "attempts": [{"window_rmse": v} for v in values],
        }

    control = row("source", [1.0, 1.01])
    tied = row("term", [0.93, 0.97])
    better = row("coupled", [0.83, 0.87])
    comparisons = runner._contrasts([control, tied, better], 0.04)
    assert [c["status"] for c in comparisons] == ["no_clear_separation", "lower"]
    assert comparisons[-1]["reduction_range"] == pytest.approx([0.13, 0.18])
    assert (
        runner._contrasts([control | {"agreement": False}, better], 0.04)[0]["status"]
        == "unresolved"
    )


def test_unresolved_controls_and_ambiguous_exposure_withhold(system, tmp_path):
    evidence = _evidence(system)
    system["train"][0]["inputs"]["u"][1] = 1
    result = runner._comparison(
        tmp_path, "version", system, system, evidence, _feedback(), 100, None
    )
    assert result["status"] == "withheld" and not (tmp_path / "plan.json").exists()


def test_unchanged_does_not_excuse_wrong_replay_score(system):
    e = solver.refit_feedback.engine_for(system)
    evidence = _evidence(system)
    limits = solver.anchors(e, evidence, system["curves"], system["curves"])
    shot = solver.optimize(
        solver.BlockSearch(system, system, evidence, ["k", "h"], "window"), 0
    )
    bad = audit._audit(
        e, system, system, evidence, limits, "window", shot | {"objective": 0.1}
    )
    assert "objective replay mismatch" in bad["violations"]


def test_no_scope_creep_for_duplicate_arms_and_frozen_parameters(system):
    e = solver.refit_feedback.engine_for(system)
    initial = system["fit"]["parameters"]
    evidence = _evidence(system)
    shot = solver.optimize(
        solver.BlockSearch(system, system, evidence, ["k", "h"], "window"), 0
    )
    changed = initial | {"k": initial["k"] + 5}
    with pytest.raises(ValueError, match="outside"):
        audit._validate(
            shot | {"parameters": changed, "terminal": changed},
            ["k", "h"],
            100,
            initial,
            0,
        )
    bad = system | {"expanded_route": {"upstream_gain": "k"}, "expanded_sha256": "x"}
    trial = pr.release._check(e, initial | {"k": initial["k"] + 0.01})
    assert "expanded coordinate bounds" in audit._preserve(e, bad, system, trial)
