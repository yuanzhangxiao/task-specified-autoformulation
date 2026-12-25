"""Public input conventions must survive a round trip through a solver."""

import json
import sys

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.data import Trajectory
from autoformalism.expressions import ValidationContext, compile_candidate
from autoformalism.fitting import FitConfig, simulate_trajectory
from autoformalism.schemas import CandidateModel
from scripts import check_benchmark_forcing as fixture


@pytest.mark.parametrize("mode", fixture.MODES)
def test_independent_integration_and_swapped_convention(mode):
    case = fixture.request(mode)
    t, u = case["time_seconds"], case["u_volts"]
    result = [case["y0_volts"]]
    for i in range(len(t) - 1):

        def rhs(s, y, i=i):
            level = np.interp(s, t, u) if mode == "linear" else u[i]
            return (level - y) / case["tau_seconds"]

        solution = solve_ivp(
            rhs, t[i : i + 2], result[-1:], rtol=1e-11, atol=1e-13, method="DOP853"
        )
        assert solution.success
        result.append(float(solution.y[0, -1]))
    assert fixture.check(mode, {"y": result})["max_abs_error_volts"] < 1e-10
    other = "linear" if mode == "held" else "held"
    wrong = fixture.check(other, {"y": result})
    assert not wrong["passes"] and wrong["matches_other_convention"] == mode


def test_project_simulator_reads_linear_knots():
    problem = fixture.request("linear")
    model = CandidateModel.model_validate(
        {
            "candidate_id": "rc_control",
            "parent_candidate_id": None,
            "change_summary": "Forced linear relaxation.",
            "states": [
                {"name": "x", "kind": "latent", "unit": "V", "description": "Voltage"}
            ],
            "state_equations": [{"state": "x", "rhs": "(u-x)/tau"}],
            "parameters": [{"name": "tau", "scope": "global", "role": "coefficient"}],
            "initial_conditions": [
                {"state": "x", "scope": "global", "fixed_value": problem["y0_volts"]}
            ],
            "observation_mappings": [{"channel": "y", "expression": "x", "unit": "V"}],
        }
    )
    context = ValidationContext(targets=("y",), external_inputs=("u",), auxiliaries=())
    time = np.array(problem["time_seconds"])
    trajectory = Trajectory(
        "input_check",
        time,
        {"y": np.zeros_like(time)},
        {},
        {"u": np.array(problem["u_volts"])},
        {},
        {},
    )
    rollout = simulate_trajectory(
        compile_candidate(model, context),
        trajectory,
        {"tau": problem["tau_seconds"]},
        {},
        FitConfig(
            integration_method="DOP853",
            relative_tolerance=1e-10,
            absolute_tolerance=1e-12,
        ),
    )
    assert rollout.success, rollout.message
    assert fixture.check("linear", {"y": rollout.states[0].tolist()})["passes"]


@pytest.mark.parametrize(
    "values",
    [[], [True] * 9, ["0"] * 9, [float("nan")] * 9, [1e300] * 8, [10**400] * 9],
)
def test_bad_observations(values):
    with pytest.raises(ValueError):
        fixture.check("linear", {"y": values})


def test_cli_rejects_swapped_or_duplicated_fields(tmp_path, monkeypatch, capsys):
    path = tmp_path / "answer.json"
    monkeypatch.setattr(
        sys, "argv", ["check", "--convention", "linear", "--check", str(path)]
    )
    path.write_text(json.dumps({"y": fixture.reference("held")}))
    assert fixture.main() == 1
    assert json.loads(capsys.readouterr().out)["matches_other_convention"] == "held"
    path.write_text('{"y":[],"y":[]}')
    with pytest.raises(SystemExit) as error:
        fixture.main()
    assert error.value.code == 2
