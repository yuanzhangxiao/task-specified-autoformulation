"""Reachability controls use an artificial proposer with knowledge of the operation."""

from dataclasses import asdict

import numpy as np
from scipy.signal import lsim

from scripts.flow_verifier import engine
from scripts.function_revision import audit, trials
from scripts.independent_verifier import training
from scripts.joint_fitting import recovery
from scripts.model_discovery import inputs
from tests.test_feedback_paths_fit import oscillator
from tests.test_flow_verifier_engine import reading
from tests.test_function_revision_geometry import profile
from tests.test_independent_verifier_measurement import law
from tests.test_process_evidence_interpret import B


def signal(i, fn):
    time = np.linspace(0.0, 60.0, 121)
    u = np.sin((0.28 + 0.041 * i) * time + 0.34 * i)
    u = 2 * (u - u.min()) / np.ptp(u) - 1
    fine = np.linspace(0.0, 60.0, 120 * 32 + 1)
    driver = np.interp(fine, time, u)
    force = 0.2 * driver + fn(np.tanh(driver))
    system = ([[-0.4, -0.5], [0.25, -0.2]], [[1.0], [0.0]], [[1.0, 0.0]], [[0.0]])
    _, response, _ = lsim(system, force, fine, X0=[0.1 * i, 0.0])
    return {
        "trajectory_id": f"train_{i:03}",
        "time": time.tolist(),
        "targets": {"position": response[::32].tolist()},
        "inputs": {"drive": u.tolist()},
        "auxiliaries": {"load": np.cos(time + i).tolist()},
        "covariates": {},
    }


def prepared(fn):
    t = training.Training.prepare(B, [signal(i, fn) for i in range(6)])
    noise = law() | {"post_start_errors": "none", "target_sd": {"position": 0.0}}
    c = engine.context(t, reading("path"), noise)
    problem = inputs.Problem(t, c, (), {})
    _, m = oscillator()
    f, _, p = profile()
    p = p * 0.72
    result = recovery.assess(B, t.data, f, p)
    model = asdict(m)
    review = audit.assess(t, c, model, None, result)
    raw = {
        "fit": {"option": {"model": model}, "result": result},
        "assessment": review,
        "endorsed": True,
    }
    return problem, trials.parent(problem, raw)


def test_no_language_needed_when_same_equations_work(tmp_path):
    from scripts.function_revision import policy

    prob, old = prepared(lambda x: 0 * x)
    ledger = trials.Ledger(prob, tmp_path, "one", False)
    result = policy.revise_rate(ledger, old, None)
    assert result["selected"]["source"] == "refit" and result["effort"]["starts"] == 1
    assert result["gate"] == {"ask": False, "reason": "refit_adequate"}


def test_proposal_and_argument_survive_joint_fit_then_plain_open_loop(
    tmp_path, monkeypatch
):
    """This deliberately favorable responder knows the true missing term."""
    from autoformalism.research.integrated_forecast import inputs as schedule
    from scripts.discovery_llm import collect
    from scripts.discovery_llm import protocol as p
    from scripts.discovery_llm.dialogue import Dialogue
    from scripts.function_revision import deploy, optimize, policy
    from tests.test_function_revision_exchange import answer

    prob, old = prepared(lambda x: x**5)
    ledger = trials.Ledger(prob, tmp_path, "one", False)
    ident = p.profile("qwen4-35b-a3b", 2)
    conversation = Dialogue(tmp_path / "language", ident, live=True)
    calls = []

    def fake(body):
        import json

        calls.append(body)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        data = json.loads(body["messages"][1]["content"])["training"]
        assert data["target_rate"] == "y1"
        assert data["surface"]["rows"]
        assert "train_00" not in str(body)
        assert data["nonlinear_fits"] and data["binding_checks"]
        return answer(body, {"first": "T**5", "second": "1/T", "third": "unknown"})

    monkeypatch.setattr(collect, "post", fake)
    decision = policy.revise_rate(ledger, old, conversation)
    assert len(calls) == 1
    winner = decision["selected"]
    assert decision["gate"]["ask"] and winner["source"] == "proposal"
    assert winner["addition"]["term"]["operation"] == "T**5"
    assert winner["result"]["loss"] < 1e-8 and winner["deletion"]["change"] > 0
    assert decision["effort"]["starts"] <= 7 and decision["effort"]["calls"] <= 7 * 108
    monkeypatch.setattr(
        optimize, "run", lambda *a: (_ for _ in ()).throw(AssertionError())
    )
    check = trials.Ledger(prob, tmp_path, "one", True)
    assert decision == policy.revise_rate(
        check, old, Dialogue(tmp_path / "language", ident, verify=True)
    )
    assert len(calls) == 1
    # An extra synthetic command is used only now. The ODE receives no outcomes.
    row = signal(8, lambda x: x**5)
    pred = deploy.answer(
        prob.data, {"selected": winner, "supported": True}, schedule(row)
    )
    assert not pred["curve"]["fallback"] and pred["supported"]
    x = pred["curve"]["targets"]["position"]
    assert (
        x[0] == row["targets"]["position"][0]
        and max(abs(np.subtract(x, row["targets"]["position"]))) < 1e-5
    )
