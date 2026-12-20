"""Mechanism-independent numerical and decision checks on synthetic events."""

import numpy as np
import pytest
from scipy.optimize import lsq_linear

from scripts.orion_cycles import model as m
from scripts.orion_feedback.data import Event
from scripts.orion_identify import solve


def waves():
    t = np.linspace(0, 7, 47)
    return [Event(t, a * np.sin(t), np.sin(2 * t + a)) for a in (-0.6, 0.0, 0.5)]


def test_profile_box_and_degenerate_readouts():
    rng = np.random.default_rng(409)
    A = rng.normal(size=(134, 2))
    for matrix in (A, A * [0, 1], np.column_stack([A[:, 0]] * 2), A * 0):
        for theta in ([-2.0, 1.1], [1.0, 4.0], [0.1, -0.8], [0.2, 1.0]):
            b = matrix @ theta + rng.normal(size=len(A)) * 0.1
            x = solve.linear(matrix, b)
            expected = lsq_linear(
                matrix, b, bounds=(m.LOW[solve.READ], m.HIGH[solve.READ])
            )
            assert np.all(x >= m.LOW[solve.READ]) and np.all(x <= m.HIGH[solve.READ])
            assert (
                np.linalg.norm(matrix @ x - b) <= np.linalg.norm(expected.fun) + 1.0e-8
            )


def test_readout_screen_matches_actual_rollout():
    pytest.importorskip("casadi")
    data = waves()
    judge = m.search.Judge(data)
    points = list(solve.proposed("fast+", None, data, 0.7))[:4]
    result = solve.screen(judge.sim, points)
    assert judge.sim.loss(result["start"]) == pytest.approx(
        min(result["losses"]), abs=1e-11
    )
    assert min(result["losses"]) <= min(judge.sim.loss(x) for x in points) + 1e-12


def test_start_pool_independent_or_local():
    left, right = m.search.initial(True, 1, None), m.search.initial(False, -1, None)
    for slot in solve.STARTS[1:]:
        a = np.array(list(solve.proposed(slot, left, waves(), 0.4)))
        b = np.array(list(solve.proposed(slot, right, waves(), 0.4)))
        assert (a[:, 1] == 0.4).all() and (a >= m.LOW).all() and (a <= m.HIGH).all()
        assert np.array_equal(a, b) == (not slot.startswith("local"))
    with pytest.raises(ValueError, match="Unknown"):
        list(solve.proposed("extra", left, waves(), 0.4))


def test_only_training_safe_risk_choices():
    def score(loss, risk):
        return {"training_nmse": loss, "optimizer": {"selection": {"risk": risk}}}

    trials = {s: {"slot": s} for s in solve.STARTS}
    for s, values in [
        ("polish", (0.3, 0.4)),
        ("local1", (0.18, 0.46)),
        ("fast-", (0.176, 0.8)),
    ]:
        trials[s]["model"] = score(*values)
    result, _ = solve.decisions(score(0.2, 0.5), trials)
    assert result["choices"] == {
        "original": "original",
        "polish": "original",
        "local": "local1",
        "expanded": "local1",
        "loss": "fast-",
    }
    assert result["near"] == ["local1", "fast-"]
    with pytest.raises(ValueError, match="contaminated"):
        solve.decisions(score(0.2, 0.5), trials | {"informed": {"slot": "informed"}})
    with pytest.raises(ValueError, match="Incompatible"):
        solve.trial([], {}, "fast+", informed={})


def test_poststart_timing_distance_and_missing_coverage():
    from scripts.orion_identify import measure

    vals = measure.event_error([0, 1, 4], [7, 1, 3], [7, 4, 2], 2.0)
    assert vals["nmse"] == pytest.approx(1.25) and vals["max_delay"] == -3.0
    with pytest.raises(ValueError, match="Invalid response"):
        measure.event_error([0, 1], [1, 2], [2, 2], 1.0)
    q = {"time": [0, 1], "inputs": {"signal": [0, 2]}}
    assert measure.support(q, [q], {"input": 1})["identical_commands"] == 1
    r = {"time": [1, 1.5, 2], "inputs": {"signal": [0, 1, 0]}}
    assert measure.support(q, [r], {"input": 2})[
        "nearest_command_rms"
    ] == pytest.approx(np.sqrt(1 / 6))
    part = {
        "a": {"arms": {"m": {"nmse": 1, "dop853_gap_sd": 1e-9}}},
        "b": {"arms": {"m": {"failure": "bad grid"}}},
    }
    summary = measure.summary(part, ["m"])["m"]
    assert summary["mean"] is None and summary["n"] == 1 and summary["expected"] == 2


def test_slot_recovery_binding(tmp_path):
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from autoformalism.staged_topology import content_hash
    from scripts.orion_identify.run import recover

    path = tmp_path / "case"
    path.mkdir()
    content = {
        "plan": content_hash(["seal", "case", "slow+"]),
        "value": {"slot": "slow+", "failure": "unset"},
    }
    sealed_write(path / "slow+.json", content)
    assert recover(tmp_path, "case", "seal", ["slow+"])["slow+"] == content["value"]
    with pytest.raises(ValueError, match="binding"):
        recover(tmp_path, "case", "different", ["slow+"])
    (path / "slow+.json").write_text("{}")
    with pytest.raises((KeyError, ValueError)):
        recover(tmp_path, "case", "seal", ["slow+"])


def test_informed_refit_uses_the_destination_chart_and_replays(monkeypatch):
    pytest.importorskip("casadi")
    from scripts.orion_feedback.data import prepare, start_evidence
    from scripts.orion_feedback.model import _seal
    from scripts.orion_identify import measure
    from scripts.orion_selection.phase import _oriented

    rows = [
        {
            "time": w.t.tolist(),
            "targets": {"motion": w.y.tolist()},
            "inputs": {"forcing": w.u.tolist()},
            "covariates": {},
            "auxiliaries": {},
            "trajectory_id": f"train_{i:03d}",
        }
        for i, w in enumerate(waves())
    ]

    def model(rows):
        source, target, units, raw = prepare(rows)
        data, signs = _oriented(raw)
        p = m.search.initial(False, 1, None)
        return _seal(
            {
                "input": source,
                "target": target,
                "scales": units,
                "orientation": signs,
                "structure": {
                    "contrast": start_evidence(data),
                    "constant_command_turns": [],
                },
                "route": "stable",
                "equations": m.equations(),
                "protocol": m.VERSION,
                "parameters": dict(zip(m.NAMES, p.tolist(), strict=True)),
            }
        )

    subset = rows[:2]
    parent, full = model(subset), model(rows)
    monkeypatch.setattr(solve, "CAP", 3)
    trial = solve.trial(subset, parent, "informed", informed=full)
    assert "model" in trial["initial"] and "model" in trial
    data, _ = solve.context(subset, parent)
    info = measure.diagnostic(subset, m.search.Judge(data), full, trial)
    assert info["unprojected_gap_sd"] < 1.0e-7
    assert info["refined"]["dop853_gap_sd"] < 1.0e-5
    assert trial["model"]["scales"] == parent["scales"] != full["scales"]
    with pytest.raises(ValueError, match="contract"):
        solve.trial(subset, full, "informed", informed=parent)


def test_diagnostic_requires_unchanged_clean_forecasts(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.graph_release import release
    from scripts.orion_identify import panel

    one = {
        "trajectory_id": "train_002",
        "time": [0.0, 1.0, 2.0],
        "inputs": {"x": [0.0, 1.0, 1.0]},
        "targets": {"y": [0.0, -1.0, 1.0]},
        "covariates": {},
        "auxiliaries": {},
    }
    monkeypatch.setattr(release, "packet", lambda _: ("example", [one]))
    jobs = {"event/fold": ({"omit": ["train_002"]}, [one], None)}
    ledger = {
        "event/fold": (
            {"near": ["original"]},
            {"original": {"target": "y", "scales": {"input": 1.0, "output": 1.0}}},
            {},
        )
    }
    monkeypatch.setattr(
        m, "predict", lambda _model, q: {"y": [q["initial"]["y"], 0.0, 0.0]}
    )
    a = SimpleNamespace(root=tmp_path, public=tmp_path, stage="diagnose")
    with pytest.raises(FileNotFoundError):
        panel.forecasts(a, "bound", jobs, ledger)
    a.stage = "issue"
    sealed = panel.forecasts(a, "bound", jobs, ledger)
    one["targets"]["y"][1] = -5.0
    a.stage = "diagnose"
    assert sealed == panel.forecasts(a, "bound", jobs, ledger)
    one["targets"]["y"][0] = 1.0
    with pytest.raises(ValueError, match="Unexpected"):
        panel.forecasts(a, "bound", jobs, ledger)


def test_supported_gap_requires_the_same_evidence_across_grids():
    from scripts.orion_identify.measure import supported_gap

    base = {"nmse": 0.05, "coarse_nmse": 0.051, "dop853_nmse": 0.05}
    better = {k: v - 0.01 for k, v in base.items()}
    diag = {"projected": {}, "refined": better}
    assert supported_gap({"a": base}, diag) == pytest.approx(0.01)
    assert supported_gap({"a": base, "b": better | {"nmse": 0.03}}, diag) == 0
    assert supported_gap({"a": base}, {"projected": {}, "refined": {}}) is None
