"""Test compensation probes on a synthetic ramp, direct and delayed responses."""

import json
from copy import deepcopy

import pytest

from autoformalism.research import feedback_paths as paths
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash


def _fit(spec, **updates):
    graph = spec["graph"]
    formula = solver.validate_formula(graph, spec["formula"])
    params = formula["parameters"] | updates
    return {
        "status": "fitted",
        "parameters": params,
        "formula_sha256": content_hash(formula),
        "graph_sha256": content_hash(graph),
        "effective_sources": solver._effective_sources(graph, formula, params),
        "scales": dict.fromkeys(["velocity", "displacement", "sensor"], 1.0),
        "rk4_substeps": 4,
    }


@pytest.fixture
def ramp():
    graph = {
        "variable_types": {
            "sensor": "algebraic",
            **dict.fromkeys(["displacement", "velocity", "relay"], "differential"),
        },
        "sources": {
            "velocity": ["force"],
            "displacement": ["velocity", "force"],
            "sensor": ["relay"],
            "relay": ["velocity"],
        },
        "initializers": {
            "velocity": {"mode": "observed_initial", "channel": "velocity"},
            "displacement": {"mode": "observed_initial", "channel": "displacement"},
            "relay": {"mode": "value", "scope": "shared_training"},
        },
    }
    formula = {
        "equations": {
            "velocity": "boost*force",
            "displacement": "velocity+direct*force",
            "relay": "velocity",
            "sensor": "relay",
        },
        "initializers": {"relay": "0"},
        "parameters": {"boost": 2.0, "direct": 2.0},
    }
    spec = {"graph": graph, "formula": formula}
    t = [0.0, 0.25, 1.0, 2.0]
    train = []
    for i in range(2):
        train.append(
            {
                "trajectory_id": f"train_{i}",
                "time": t,
                "inputs": {"force": [i * u for u in t]},
                "targets": {
                    "velocity": [0] * 4,
                    "displacement": [i * (u * u + u**3 / 3) for u in t],
                    "sensor": [i * u**3 / 3 for u in t],
                },
                "covariates": {},
                "auxiliaries": {"feedback0": [0] * 4},
            }
        )
    pair = {
        "driver": "force",
        "on": "train_1",
        "off": "train_0",
        "start": 1,
        "target": "displacement",
        "peak_time": 2.0,
    }
    return spec, _fit(spec), train, pair


def test_separate_direct_and_hidden_response_from_shared_compensation(ramp):
    original = deepcopy(ramp)
    report = paths.assess(*ramp, "velocity")
    assert ramp == original
    assert report["training_only"] and report["diagnostic_only"]
    assert not report["causal_attribution"]
    assert report["status"] == "scored"
    assert "curves" not in json.dumps(report, allow_nan=False)
    removal = report["removal"]
    assert removal["gain"] == "boost" and removal["value"] == 2.0
    assert removal["comparison"]["velocity"]["change_rmse"] == "lower_error"
    assert removal["comparison"]["sensor"]["panel_rmse"] == "higher_error"
    assert removal["channels"]["displacement"][
        "predicted_at_focal_peak"
    ] == pytest.approx(4.0)
    direct, lagged = report["upstream"]
    assert direct["target"] == "displacement" and direct["downstream"] == [
        "displacement"
    ]
    assert lagged["target"] == "relay" and lagged["downstream"] == ["sensor"]
    for probe in (direct, lagged):
        assert probe["status"] == "scored"
        (key,) = probe["downstream"]
        assert probe["comparison"][key]["panel_rmse"] == "higher_error"
        assert probe["comparison"]["velocity"]["panel_rmse"] == "unresolved"
    # Redirecting velocity in one equation must leave the other branch intact.
    assert direct["observed_driver"]["channels"]["sensor"][
        "change_rmse"
    ] == pytest.approx(0.0)
    assert lagged["observed_driver"]["channels"]["displacement"][
        "change_rmse"
    ] == pytest.approx(0.0)
    # At t=2, ∫velocity dt = 8/3 in the free model and trapezoidal under interpolation.
    assert direct["interpolated"]["channels"]["displacement"][
        "predicted_at_focal_peak"
    ] == pytest.approx(4.0 + 0.25 * 0.0625 / 2 + 0.75 * 1.0625 / 2 + 2.5)


def test_redirects_incoming_measured_edge(ramp):
    r = paths.assess(*ramp, "displacement")
    assert r["removal"]["gain"] == "direct"
    (p,) = r["upstream"]
    assert p["source"] == "velocity" and p["target"] == "displacement"


def test_reject_shared_inactive_or_absent_gains(ramp):
    spec, _, train, pair = ramp
    spec["formula"]["initializers"]["relay"] = "boost"
    r = paths.assess(spec, _fit(spec), train, pair, "velocity")
    assert r["removal"]["gain"] is None
    assert r["removal"]["status"] == "abstained"
    spec["formula"]["initializers"]["relay"] = "0"
    r = paths.assess(spec, _fit(spec, boost=0.0), train, pair, "velocity")
    assert r["removal"]["gain"] is None
    assert (
        paths.assess(spec, _fit(spec), train, pair, "sensor")["status"] == "abstained"
    )


def test_abstains_on_unsafe_knockout_but_retains_gain(ramp):
    spec, _, train, pair = ramp
    # Both schedules stay nonnegative. Zeroing only the boost makes velocity negative.
    spec["formula"]["equations"]["velocity"] = "boost*force+(-1)"
    train[0]["inputs"]["force"] = [t / 2 for t in train[0]["time"]]
    for row in train:
        row["targets"]["velocity"] = [0.6] * 4
    names = sorted(train[0]["targets"])
    contract = {"targets": names, "target_domains": dict.fromkeys(names, "nonnegative")}
    r = paths.assess(spec, _fit(spec), train, pair, "velocity", contract=contract)
    assert r["baseline"]["interval_checked"]
    assert r["removal"]["status"] == "abstained"
    assert r["removal"]["gain"] == "boost"
    assert "velocity domain" in r["removal"]["reason"]
    assert "channels" not in r["removal"]


def test_ambiguous_interpolation_effect_and_grid_noise_withhold_direction():
    def panel(error, gap=0.0):
        return {
            "channels": {"x": {"panel_rmse": error, "change_rmse": error}},
            "grid_gap": gap,
        }

    assert (
        paths._compare(panel(1.0), panel(0.8), {"x": 1.0}, panel(0.7))["x"][
            "change_rmse"
        ]
        == "unresolved"
    )
    assert paths._compare(panel(1.0, 0.02), panel(0.97), {"x": 1.0})["x"] == {
        "change_rmse": "unresolved",
        "panel_rmse": "lower_error",
    }


def test_rejects_mismatched_or_unsafe_evidence(ramp):
    spec, fit, train, pair = ramp
    with pytest.raises(ValueError, match="Unverified"):
        paths.assess(spec, fit | {"effective_sources": {}}, train, pair, "velocity")
    with pytest.raises(ValueError, match="observed outputs"):
        paths.assess(*ramp, "relay")
    with pytest.raises(ValueError, match="matching training"):
        paths.assess(spec, fit, train, pair | {"start": 2}, "velocity")
    with pytest.raises(ValueError, match="peak time"):
        paths.assess(spec, fit, train, pair | {"peak_time": 1.0}, "velocity")
    for bad in ("val_0", "test_0", "train_1"):
        train[0]["trajectory_id"] = bad
        with pytest.raises(ValueError, match="unique train"):
            paths.assess(*ramp, "velocity")
