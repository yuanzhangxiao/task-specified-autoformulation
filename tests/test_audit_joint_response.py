"""Restricted-response diagnostics must isolate gain changes and preserve failures."""

import pytest

from scripts import audit_joint_response as probe
from tests.test_candidate_fitting import _case


def test_only_single_use_additive_input_gains_and_target_rates():
    formula = {
        "equations": {
            "x": "g*(dose-(0.0))+b*food+shared*dose+off*(dose-1)",
            "y": "exp(k)/2*(x-y)+r*dose+multi*dose*x+abs(p)*dose",
        },
        "initializers": {"x": "shared"},
        "parameters": dict.fromkeys(
            ("g", "b", "shared", "off", "k", "r", "multi", "p"), 1.0
        ),
    }
    direction = {"driver": "food", "target": "x", "expected_sign": 1}
    assert probe.coordinates(formula, "dose", "y", [direction]) == {
        "gains": ["g", "r"],
        "orientation": {"b": 1},
        "rates": ["k"],
    }
    with pytest.raises(ValueError, match="Ambiguous"):
        probe.coordinates(
            formula, "dose", "y", [direction, direction | {"expected_sign": -1}]
        )
    with pytest.raises(ValueError, match="independently"):
        probe.coordinates(formula, "food", "y", [direction])
    with pytest.raises(ValueError, match="independently"):
        probe.coordinates(formula, "missing", "y", [])


def test_direction_control_is_not_an_implicit_refit():
    params = {"m": -2, "d": -2, "x": 3}
    seed = {"m": -0.1, "d": -0.2, "x": 1}
    oriented = probe._anchor(params, seed, {"m": 1, "d": -1})
    assert oriented == params | {"m": 0.1}
    assert params["m"] == -2
    with pytest.raises(ValueError, match="nonzero"):
        probe._anchor(params, seed | {"m": 0}, {"m": 1})


def test_measure_distinct_signed_extremum_only_after_input_change():
    pair = {
        "on": "train_0",
        "off": "train_1",
        "start": 1,
        "target": "Y",
        "rms": 2,
        "rmse": 1,
        "predicted": 1,
        "peak_time": 2,
    }
    values = [
        {"trajectory_id": f"train_{i}", "time": [0, 1, 2, 3], "predicted": {"Y": y}}
        for i, y in enumerate(([20, 2, 3, -3], [2, 2, 2, 2]))
    ]
    result = probe._response(pair, values)
    assert result["relative_rmse"] == 0.5
    assert (result["predicted_extremum_time"], result["predicted_extremum"]) == (3, -5)
    assert (result["peak_time"], result["predicted"]) == (2, 1)
    with pytest.raises(ValueError, match="one informative"):
        probe._required({"contrasts": {"pairs": []}})


def test_restricted_fit_preserves_other_events_and_resumes(tmp_path, monkeypatch):
    contract, spec, train = _case()
    contract["directions"] = []
    train[0]["inputs"]["d"][1] = 2.25  # leave one matched control
    actual = probe.fitting.fit_candidate(contract, spec, train, calls_per_start=90)
    actual["fit"]["parameters"]["b"] = 0.8
    monkeypatch.setattr(
        probe.audit_joint_domain,
        "load_parent",
        lambda *_: (contract, train, spec, actual, actual),
    )
    result = probe._parent(tmp_path, tmp_path, 0, "pin")
    arm = result["arms"]["gains"]
    assert arm["restricted_agreement"]
    assert not result["baseline"][-1]["response"]["adequate"]
    for row in arm["starts"]:
        assert row["shot"]["terminal_matches"]
        for baseline, replay in zip(result["baseline"], row["replays"], strict=True):
            assert replay["response"]["adequate"] and not replay["violations"]
            for key in ("train_0", "train_1"):
                assert replay["curve_hashes"][key] == baseline["curve_hashes"][key]
    monkeypatch.setattr(probe, "_start", lambda *_: pytest.fail("refit on resume"))
    assert probe._parent(tmp_path, tmp_path, 0, "pin") == result
    with pytest.raises(ValueError, match="identity"):
        probe._parent(tmp_path, tmp_path, 0, "changed")


def test_no_agreement_if_an_intermediate_or_only_one_grid_passes(tmp_path):
    shot = {"feature_mse": 0.1, "terminal_matches": True}
    valid = {"report": {"nmse": 0.1}, "violations": []}
    bad = valid | {"violations": ["target"]}
    good = probe._compare(shot, [valid, valid], 0)
    for other in (
        probe._compare(shot, [bad, valid], 1),
        probe._compare(shot | {"terminal_matches": False}, [valid, valid], 1),
        probe._compare(shot, [{"violations": ["failure"]}], 1),
    ):
        assert not probe.fitting._agreement([good, other], 2)
    with pytest.raises(ValueError, match="outside"):
        probe.run(tmp_path, tmp_path / "nested")


def test_case_figure_rejects_mixed_studies(tmp_path, monkeypatch):
    from scripts import report_joint_response as report

    source = tmp_path / "source"
    done = probe.sealed_write(source / "completed.json", {"decisions": {}})
    monkeypatch.setattr(report, "COMPLETED", done["artifact_sha256"])
    for valid in (True, False):
        audit = tmp_path / str(valid)
        plan = probe.sealed_write(
            audit / "response/plan.json",
            {
                "source": done["artifact_sha256"] if valid else "another run",
                "training_only": True,
            },
        )
        summary = probe.sealed_write(
            audit / "response/response.json",
            {
                "plan": plan["artifact_sha256"],
                "promotion_allowed": False,
            },
        )
        if valid:
            assert report._load(source, audit) == summary
        else:
            with pytest.raises(ValueError, match="archived"):
                report._load(source, audit)
