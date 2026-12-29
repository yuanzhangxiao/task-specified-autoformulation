"""From public construction through a local collector to an open-loop forecast."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import lsim

from autoformalism.benchmarks.audited_release import seal
from autoformalism.fitting.public_fitting import content_sha256
from scripts.discovery_llm import collect
from scripts.discovery_llm import protocol as p
from scripts.model_discovery import cli
from tests.test_discovery_llm_collect import response
from tests.test_flow_verifier_engine import reading
from tests.test_function_revision_exchange import answer
from tests.test_function_revision_policy import signal
from tests.test_independent_verifier_measurement import law
from tests.test_process_evidence_interpret import B


def cascade(i, v):
    time = np.linspace(0.0, 60.0, 13)
    x = 3 * np.tanh(v)
    out = 0.5 * (time / 60) ** 2 * (v + 0.2 * (x**4 - 4 * x**2))
    return {
        "trajectory_id": f"train_{i:03}",
        "time": time.tolist(),
        "targets": {"position": out.tolist()},
        "inputs": {"drive": [float(v)] * len(time)},
        "auxiliaries": {"load": [0.0] * len(time)},
        "covariates": {},
    }


def extra_signal(i):
    """An additive forcing outside the seven original forms, with a decoy."""
    t = np.linspace(0, 60, 121)

    def level(a):
        return 2 * (a - a.min()) / np.ptp(a) - 1

    u = level(np.sin((0.28 + 0.041 * i) * t + 0.34 * i))
    v = level(np.cos((0.47 - 0.023 * i) * t + 0.56 * i))
    g = np.linspace(0, 60, 120 * 32 + 1)
    ua = np.interp(g, t, u)
    z = 3 * np.tanh(ua)
    force = 0.2 * ua + 1.5 * z * np.exp(-(z**2))
    system = ([[-0.4, -0.5], [0.25, -0.2]], [[1.0], [0.0]], [[1.0, 0.0]], [[0.0]])
    _, out, _ = lsim(system, force, g, X0=[0.1 * i, 0.0])
    return {
        "trajectory_id": f"train_{i:03}",
        "time": t.tolist(),
        "targets": {"position": out[::32].tolist()},
        "inputs": {"drive": u.tolist()},
        "auxiliaries": {"load": v.tolist()},
        "covariates": {},
    }


def packet_at(folder, fifth=False, *, examples=None):
    quote = "Drive influences position through internal dynamics."
    task = B.task.model_dump(mode="json")
    noise = law() | {"post_start_errors": "none", "target_sd": {"position": 0.0}}
    raw = examples or (
        [signal(i, lambda x: x**5) for i in range(6)]
        if fifth
        else [cascade(i, v) for i, v in enumerate(np.linspace(-1.0, 1.0, 9))]
    )
    rows = [
        {
            (
                "external_inputs"
                if k == "inputs"
                else "fixed_covariates"
                if k == "covariates"
                else k
            ): v
            for k, v in item.items()
        }
        for item in raw
    ]
    train = {"name": "train", "rows": rows, "fingerprint": content_sha256(rows)}
    prompt = "A. Task\n- " + quote + "\nB. Other"
    packet = folder / ("packet_" + content_sha256([prompt, task, noise, train])[:16])
    packet.mkdir(parents=True, exist_ok=True)
    (packet / "proposer_prompt.txt").write_text(prompt)
    for name, item in (("observation", noise), ("task", task), ("train", train)):
        path = packet / (name + ".json")
        if not path.exists():
            seal(path, item)
    spec = reading("path")
    spec["L2"].update(quote=quote, explanation="A driving action is required.")
    request = folder / "request.json"
    request.write_bytes(
        p.encode(
            {
                "version": 1,
                "packet": packet.name,
                "reading": spec,
                "limits": [],
                "sketches": [],
            }
        )
    )
    return [str(packet), str(request)]


def step(result, folder, send):
    cache = folder / ("worker-" + result["stage"])
    item = collect.collect(
        Path(result["plan"]), result["plan_sha256"], cache, send=send
    )
    flag = "--reply" if result["stage"] == "graph" else "--function-reply"
    return [flag, str(item["path"]), item[p.SEAL]]


def demonstration(folder, run, fifth=False):
    args = [
        "fit",
        *packet_at(folder, fifth),
        str(folder / "result"),
        "--model",
        "gpt-oss-120b",
        "--function-expansion",
    ]
    pending = run(args)
    if pending.get("stage") == "graph":
        args += step(pending, folder, response)
        pending = run(args)
    if pending.get("stage") == "function":
        correct = "T**5" if fifth else "T**4-4*T**2"
        args += step(
            pending,
            folder,
            lambda b: answer(b, {"first": correct, "second": "bad", "third": "bad"}),
        )
        pending = run(args)
    return args, pending


def dispatch(args):
    from contextlib import redirect_stdout
    from io import StringIO

    with redirect_stdout(StringIO()) as out:
        cli.main(args)
    return json.loads(out.getvalue())


def test_cli_graph_fit_feedback_replacement_replay_and_forecast(tmp_path):
    """Full pipeline on an exploratory wiring control, without any HTTP calls."""
    from autoformalism.research.integrated_forecast import inputs as schedule

    packet, request = packet_at(tmp_path, examples=[extra_signal(i) for i in range(6)])
    dest = tmp_path / "run"
    args = [
        "fit",
        packet,
        request,
        str(dest),
        "--model",
        "gpt-oss-120b",
        "--function-expansion",
    ]
    first = dispatch(args)
    assert first["stage"] == "graph" and first["turn"] == 0
    replies = step(first, tmp_path, response)
    second = dispatch(args + replies)
    assert second["stage"] == "function" and second["status"] == "awaiting_responses"
    assert (dest / "base/result.json").exists()
    assert dispatch(args) == second
    plan = p.load(Path(second["plan"]), second["plan_sha256"])
    above = p.load(dest / "screen.json", plan["previous"])
    assert not above["initial_gate"]["ask"] and above["gate"]["ask"]
    prompt = json.loads(plan["jobs"][0]["body"]["messages"][1]["content"])
    assert "surface" in prompt["training"] and "replacement" in prompt["training"]
    training = prompt["training"]
    included = next(r for r in above["slots"] if r["slot"] == above["incumbent"])
    assert training["training_nmse"] == included["result"]["loss"]
    assert (
        training["training_nmse_by_target"]["y1"] == included["result"]["per_target"][0]
    )
    assert training["replacement"]["current_term"] == included["addition"]
    assert "incremental" in training["replacement"]["comparison_role"]
    assert "F(T) - F(0)" in training["equations"][0]
    assert "train_00" not in str(prompt)
    right = {"first": "T*exp(-T**2)", "second": "not_valid", "third": "bad"}
    correct = step(second, tmp_path, lambda b: answer(b, right))
    summary = dispatch(args + correct)
    assert (
        summary["source"] == "proposal"
        and summary["physical_identity"] == "unestablished"
    )
    assert summary["training_nmse"] < 1e-6 and summary["before_nmse"] > 0.01
    assert summary["would_ask"] and summary["recheck"] == "additional_shape_supported"
    assert summary["effort"]["logical_calls"] == 1 and summary["effort"]["starts"] == 7
    assert dispatch([*args, "--verify"]) == summary
    assert dispatch(args + replies + correct) == summary
    pin = summary[p.SEAL]
    spec = ["review", packet, str(dest), pin, summary["interpretation"]]
    info = dispatch(spec)
    assert any("T*exp(-T**2)" in s for s in info["equations"])
    assert info["source"] == "proposal" and info["physical_identity"] == "unestablished"
    control = [
        "expand",
        packet,
        request,
        str(dest / "base"),
        summary["base"],
        str(tmp_path / "control"),
    ]
    lib = dispatch([*control, "--mode", "library"])
    assert lib["effort"]["starts"] == summary["effort"]["starts"]
    assert (
        lib["effort"]["logical_calls"] == 0
        and lib["training_nmse"] > summary["training_nmse"]
    )
    with pytest.raises(ValueError, match="same language model"):
        dispatch([*control, "--model", "gemma-4-31b-it"])

    # The following schedules are first supplied after both choices.
    path = tmp_path / "schedules.json"
    queries = [extra_signal(i) for i in (7, 8)]
    request_body = {
        "packet": Path(packet).name,
        "batch": [
            {"slot": str(i), "schedule": schedule(r)} for i, r in enumerate(queries)
        ],
    }
    path.write_bytes(p.encode(request_body))
    target = tmp_path / "issued"
    predict = ["forecast", packet, str(dest), pin, str(path), str(target)]
    receipt = dispatch(predict)
    assert dispatch([*predict, "--verify"]) == receipt
    saved = p.load(target / "forecasts.json", receipt["forecasts"])
    for i, q in enumerate(queries):
        c = saved["responses"][str(i)]["forecast"]["curve"]
        out = c["targets"]["position"]
        assert not c["fallback"] and out[0] == q["targets"]["position"][0]
        assert max(abs(np.subtract(out, q["targets"]["position"]))) < 1e-3
    request_body["batch"][0]["schedule"]["targets"] = queries[0]["targets"]
    path.write_bytes(p.encode(request_body))
    with pytest.raises(ValueError, match="Expected exactly"):
        dispatch(predict)
    with pytest.raises(ValueError):
        dispatch([*spec[:-1], "0" * 64])
    with pytest.raises(ValueError):
        dispatch([*args, "--model", "gemma-4-31b-it"])
