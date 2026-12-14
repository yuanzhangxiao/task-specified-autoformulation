"""The pilot proposes nested alternatives only for replicated fitting discrepancies."""

from copy import deepcopy

import pytest

from scripts.run_response_memory import CONTROL, nominate
from tests.test_response_memory import _case


def evidence():
    p = {
        "persistent_early": True,
        "event": "train_0",
        "observed_changes": [1.0, -1.0],
        "predicted_changes": [[-1.0, -1.0], [-1.0, -2.0]],
    }
    return {
        "action": "retain_original",
        "proposal_request": {
            "action": "request_alternative_hypothesis",
            "target": "I",
            "scope": "localized_training_discrepancy",
            "event": "train_0",
        },
        "verified_pairs": [
            deepcopy(p) | {"source": k} for k in ("parent-shape", "parent-gap")
        ],
    }


def test_sources_are_from_current_drive_excluding_infusion_and_powers():
    item = _case()[0][1]
    e = evidence()
    assert nominate(item, e) == [CONTROL, "Gp", "Gt", "autoM0"]
    assert nominate(item, e | {"proposal_request": None}) == []
    assert nominate(item, e | {"action": "review_refit"}) == []
    item["spec"]["evidence"]["screen_by_target"]["I"]["terms"].append("u")
    with pytest.raises(ValueError, match="inventory"):
        nominate(item, e)


def test_replicated_reversal_required():
    item = _case()[0][1]
    e = evidence()
    a, b = e["verified_pairs"]
    assert nominate(item, e | {"verified_pairs": [a]}) == []
    b["predicted_changes"][1][0] = 0.0
    assert nominate(item, e) == []
    b["predicted_changes"][1][0] = -1.0
    a["event"] = "train_1"
    assert nominate(item, e) == []


def test_recovery_keeps_best_checkpoint():
    from scripts.continue_response_memory import select

    base = {"parameters": {"x": 2.0}, "feature_mse": 1.0}
    worse = base | {"feature_mse": 1.1}
    assert select(base, {}) == base
    assert select(base, {"result": worse}) == base
    assert select(worse, {"result": base}) == base


def test_final_continuation_resumes_only_the_unsettled_terminal(tmp_path, monkeypatch):
    from scripts import assess_response_memory as a

    parent = {"x": 1}
    last = {"x": 2}
    settled = {
        "success": True,
        "parameters": parent,
        "terminal": parent,
        "feature_mse": 1.0,
    }
    trial = settled | {"terminal": last, "success": False}
    result = settled | {"parameters": last, "terminal": last, "feature_mse": 0.9}
    attempts = tmp_path / "polish" / "attempts"
    attempts.mkdir(parents=True)
    a.sealed_write(attempts.parent / "plan.json", {"test": True})
    a.sealed_write(
        attempts / "model-Gp-retained-shape.json", {"result": {"result": trial}}
    )
    original = {"retained": {"trials": {"shape": trial, "gap": settled}}}
    calls = []

    def run(case, driver, minutes, mode, start):
        calls.append((driver, minutes, mode, start))
        return {"result": result}

    monkeypatch.setattr(a.recovery, "_polish", run)
    for _ in range(2):
        out = a._finish(tmp_path, "model", "Gp", None, original)
        assert out["retained"]["trials"] == {"gap": settled, "shape": result}
    assert calls == [("Gp", 10, "shape", last)]
    assert original["retained"]["trials"]["shape"] == trial


def test_zero_gain_provides_no_estimated_time():
    from scripts.assess_response_memory import _describe
    from scripts.run_response_memory import memory

    params = memory.extend({}, 25.0)
    assert _describe(params)["minutes"] is None
    assert _describe(params | {memory.GAIN: -2.0})["minutes"] == pytest.approx(25)
    with pytest.raises(ValueError, match="box"):
        _describe(params | {memory.RATE: 0})


def test_local_rate_information_keeps_bound_and_unreliable_cases_separate():
    from scripts.assess_response_memory import rate_information
    from scripts.run_response_memory import memory

    key = memory.RATE
    column = {"prediction_rms": 0.2, "after_nuisance_rms": 0.05}
    screen = {
        "columns": {key: column},
        "units": {key: 2},
        "unreliable": [],
        "at_bounds": ["other"],
    }
    actual = rate_information(screen)
    assert actual["held_at_bounds"] == ["other"]
    assert actual["conditional_rms_per_log_rate"] == pytest.approx(0.025)
    assert actual["fraction_remaining"] == pytest.approx(0.25)
    assert rate_information(screen | {"at_bounds": [key]})["status"] == "rate_at_bound"
    assert rate_information(screen | {"unreliable": ["m"]})["status"] == "unreliable"
    column.update(prediction_rms=0, after_nuisance_rms=0)
    assert rate_information(screen)["fraction_remaining"] is None
    column.update(after_nuisance_rms=1)
    with pytest.raises(ValueError, match="sensitivity"):
        rate_information(screen)


def test_hold_back_when_pair_disagrees_and_prefer_original_graph():
    from scripts.assess_response_memory import decision

    peak = {"predicted_changes": [-2, 4], "observed_changes": [8, -1], "peak_min": 4}
    shape = {"events": {"train_0": {"new": peak}}, "shape": 0.03, "issues": []}
    b = {"passed": True, "regressions": [], "shape": shape, "lag": {"gain": 1}}
    good = {"paired_stop": True, "branches": {"retained": b, "slower": b}}
    failed = good | {"paired_stop": False}

    def run(a, b):
        return decision(
            {CONTROL: {"trials": {"shape": a}}, "Gt": {"trials": {"shape": b}}},
            "train_0",
        )

    assert run(good, good)["action"] == "review_refit"
    assert run(failed, failed)["action"] == "retain_original"
    changed = deepcopy(good)
    changed["branches"]["slower"] = b | {
        "shape": shape | {"issues": ["train_0/timing"]}
    }
    assert run(failed, changed)["action"] == "retain_original"
    assert run(failed, good)["action"] == "review_edit"
    drive = {
        "rise": {
            "minutes": [5, 10],
            "observed_change": 8.0,
            "predicted_change": -2.0,
            "source_changes": {"Gp": -6.0, "Gt": 4.0},
        }
    }
    pair = deepcopy(good)
    pair["branches"] = {
        key: b | {"lag": {"gain": -1, "minutes": t}}
        for key, t in (("slower", 120), ("retained", 2))
    }
    pair["branches"]["retained"]["shape"] = shape | {"issues": ["train_0/timing"]}
    verdict = decision(
        {
            CONTROL: {"trials": {"shape": failed}, "original_drive": drive},
            "Gp": {"trials": {"gap": pair}},
        },
        "train_0",
    )
    assert verdict["action"] == "retain_original"
    assert verdict["evidence"]["edited-Gp-gap"]["timescale_ratio"] == 60
    assert "Gp (-6.0)" in verdict["text"]
    assert "both starts still predict a decline" in verdict["text"]
    with pytest.raises(ValueError, match="control"):
        decision({}, "train_0")


def test_drive_change_accounts_for_clipping_and_output_lag():
    from autoformalism.research.response_memory_diagnostics import components

    points = {"x": (1.0, 3.0), "z": (2.0, 1.0), "I": (0.0, 4.0)}
    params = {"a": 2.0, "b": -1.0}
    y = components("max(0,a*x+b*z**2)-I", params, points)
    assert y["source_changes"] == {"x": 4.0, "z": 3.0}
    assert y["floor_adjustment"] == -2.0
    assert y["tracking_difference"] == -1.0
    assert y["predicted_change"] == 4.0
    with pytest.raises(ValueError, match="Nonadditive"):
        components("max(0,a*x*z)-I", params, points)
    with pytest.raises(ValueError, match="Missing"):
        components("max(0,a*w)-I", params, points)
