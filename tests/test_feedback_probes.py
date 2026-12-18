"""Exercise the feedback path on two synthetic driven integrators."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import feedback_advice, feedback_windows
from scripts import check_feedback_probes as check
from scripts import continue_guarded_response as release
from scripts import focus_feedback_routes as local
from scripts import refit_feedback as solver
from scripts import run_feedback_probes as runner
from scripts.protected_response import _engine
from tests.test_candidate_fitting import _case


@pytest.fixture
def packet():
    c, s, train = _case()
    c["targets"].append("z")
    c["target_domains"]["z"] = "nonnegative"
    c["mode"] = "coupled"
    s["evidence"] = {"assignments": []}
    g = s["graph"]
    g["sources"]["z"] = ["d", "u"]
    g["variable_types"]["z"] = "differential"
    g["initializers"]["z"] = {"mode": "observed_initial", "channel": "z"}
    f = s["formula"]
    f["equations"]["z"] = "h*d+k*u"
    f["parameters"] = {"a": 1.0, "b": 2.0, "c": 0.4, "h": 1.0, "k": 1.0}
    train[0]["inputs"]["d"][1] = 2.25
    train[0]["targets"]["y"] = [3, 4.625, 6.25, 7.25]
    for i, row in enumerate(train):
        row["targets"]["z"] = (
            [3, 4.625, 6.25, 7.25]
            if i == 0
            else [3, 4.5 + 0.15 * (i == 2), 6 + 0.3 * (i == 2), 7 + 0.3 * (i == 2)]
        )
    e = _engine(c, s, train, 3, 8)
    locked = f["parameters"] | {"k": 0.8}
    r = release._check(e, locked)
    ref = release._check(e, f["parameters"])
    curves = e.replay({"parameters": locked})[1]["curves"]
    p = {
        "contract": c,
        "spec": s,
        "train": train,
        "seed": 3,
        "fit": r["fit"],
        "curves": curves,
        "report": r,
        "restricted": ref,
        "original": ref,
    }
    return p | {
        "events": sorted(r["events"]),
        "parent": None,
        "choice_sha256": "fixture",
        "label": "two/full",
        "action": "review_equations",
        "reason": None,
        "status": "ready",
        "numerical_agreement": True,
    }


class _Inline:
    map = staticmethod(map)


def test_known_gain_recoverable_and_resumable(packet, tmp_path, monkeypatch):
    before = deepcopy(packet["fit"])
    args = (packet, tmp_path, _Inline(), "protocol", 60)
    row = runner.diagnose(*args)
    assert row["feedback_action"] == "verify_refit"
    assert before == packet["fit"]
    note = sealed_read(tmp_path / "feedback.json")["advice"]
    assert not note["structural_impossibility_proven"]
    assert note["focus"]["target"] == "z" and not note["local_only"]
    assert note["all_free"]["agreement"]
    assert max(note["all_free"]["rmse"]) < 1e-6
    record = sealed_read(tmp_path / "assessment.json")["study"]
    for trial in record["all_free"]["strict"]["attempts"]:
        assert trial["shot"]["parameters"]["k"] == pytest.approx(0.3)
    monkeypatch.setattr(solver, "solve", lambda *_: pytest.fail("unexpected fit"))
    assert runner.diagnose(*args) == row
    with pytest.raises(ValueError, match="frozen artifact differs"):
        runner.diagnose(*args[:-1], 75)


def test_local_coordinates_are_checked_on_replay(packet):
    e = solver.engine_for(packet)
    w = feedback_windows.assess(
        packet["report"], packet["curves"], e.scales, train=packet["train"]
    )
    assert local.coordinates(e, w["selection"]) == {"b": "direct", "k": "direct"}
    attempts = [
        local.solve(packet, w, arm, start, 480)
        for arm in local.arms(e.names)
        for start in ("locked", "reduced")
    ]
    assert check.inspect(packet, w, attempts)["strict"]["agreement"]
    attempts[0]["shot"]["parameters"]["h"] += 0.001
    with pytest.raises(ValueError, match="Unsupported coordinate"):
        check.inspect(packet, w, attempts)
    with pytest.raises(ValueError, match="Missing or duplicate"):
        check.inspect(packet, w, attempts[:-1])
    packet["train"][0]["inputs"]["u"][1] = 1
    assert not local.coordinates(solver.engine_for(packet), w["selection"])


def test_fallback_does_not_claim_equation_failure(packet, tmp_path):
    # Stop all-parameter runs before a solve. Use the independently checked block.
    row = runner.diagnose(packet, tmp_path, _Inline(), "protocol", 1)
    advice = sealed_read(tmp_path / "feedback.json")["advice"]
    assert advice["all_free"]["stops"] == ["budget", "budget"]
    assert advice["local_only"] and not advice["structural_impossibility_proven"]
    assert row["feedback_action"] == "verify_refit"
    assert not advice["change_locked_decision"]


def test_no_protected_reference_does_not_launch(packet, tmp_path):
    row = runner.diagnose(
        packet | {"status": "unsupported"}, tmp_path, None, "protocol", 5
    )
    assert row["feedback_action"] == "withhold"
    assert not list(tmp_path.iterdir())


def test_partial_ablations_do_not_establish_a_tradeoff():
    group = "pair/w"
    key = "d/on/off/x/w/peak"

    def case(value, agree):
        return {
            "agreement": agree,
            "attempts": [
                {
                    "limits": {
                        "window_rmse": value,
                        "violations": [key],
                        "near_limit": [key],
                    }
                }
                for _ in (1, 2)
            ],
        }

    results = {"prior": case(1.0, True), "only_" + group: case(3.0, True)}
    assert feedback_advice._gaps(results, 0.1)[0]["group"] == group
    assert not feedback_advice._gaps(results, 2.1)
    results["prior"]["attempts"][0]["limits"]["violations"] = []
    assert not feedback_advice._gaps(results, 0.1)
    results["prior"] = case(1.0, False)
    assert not feedback_advice._gaps(results, 0.1)


def test_paths_must_agree_with_replay_tradeoff():
    probe = {
        "source": "surface",
        "target": "drain",
        "status": "scored",
        "comparison": {
            "drain": {"change_rmse": "higher_error", "panel_rmse": "higher_error"}
        },
    }
    for arm in ("observed_driver", "interpolated"):
        probe[arm] = {"channels": {"drain": {"predicted_at_focal_peak": 0.0}}}
    paths = {"upstream": [probe], "removal": {"status": "abstained"}}
    focus = {"target": "surface"}
    assert not feedback_advice._routes(paths, [], focus)[1]
    groups = [{"group": "pair/drain"}]
    assert "surface → drain" in feedback_advice._routes(paths, groups, focus)[1][0]
    probe["comparison"]["drain"]["change_rmse"] = "unresolved"
    assert not feedback_advice._routes(paths, groups, focus)[1]
    with pytest.raises(ValueError, match="descriptive"):
        feedback_advice.compose({"training_only": False}, {})


def test_revision_requires_agreed_solutions_and_persistent_error(packet):
    """An unchanged miss can be informative only after the numerical gate."""
    w = feedback_windows.assess(
        packet["report"],
        packet["curves"],
        packet["fit"]["scales"],
        train=packet["train"],
    )
    entry = check.matched(w, w["selection"])
    loss = w["selection"]["rmse"]
    a = {
        "response": entry,
        "limits": {"window_rmse": loss},
        "shot": {"stop": "completed"},
        "violations": [],
    }
    strict = {"agreement": False, "attempts": [deepcopy(a), deepcopy(a)]}
    study = {
        "paths": check.paths(packet, w),
        "all_free": {"strict": strict, "prior": {"attempts": [], "agreement": False}},
    }
    note = feedback_advice.compose(w, study)
    assert (
        note["action"] == "continue_fitting" and not note["request_equation_revision"]
    )
    strict["agreement"] = True
    note = feedback_advice.compose(w, study)
    assert note["action"] == "review_interaction" and note["request_equation_revision"]
    assert not note["structural_impossibility_proven"]
    strict["attempts"][0]["limits"]["window_rmse"] = 0.0
    assert not feedback_advice.compose(w, study)["request_equation_revision"]
    study["paths"]["source"] = "foreign"
    with pytest.raises(ValueError, match="Unmatched"):
        feedback_advice.compose(w, study)


def test_no_contrast_withholds_feedback():
    note = feedback_advice.compose(
        {"training_only": True, "causal_attribution": False, "status": "no_pair"}, {}
    )
    assert note["action"] == "withhold" and note["reason"] == "no_pair"
