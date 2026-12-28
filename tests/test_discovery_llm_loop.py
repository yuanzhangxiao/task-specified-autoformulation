"""Positive control. An artificial responder knows the missing graph after fitting."""

import json

import numpy as np
from scipy.signal import lsim

from autoformalism.benchmarks.audited_release import seal
from autoformalism.fitting.public_fitting import content_sha256
from scripts.discovery_llm import collect, runner
from scripts.discovery_llm import protocol as p
from tests.test_discovery_llm_collect import response
from tests.test_feedback_paths_graph import process
from tests.test_flow_verifier_engine import reading
from tests.test_independent_verifier_measurement import law
from tests.test_process_evidence_interpret import B


def instrument(index):
    """Drive a damped feedback system with a competing, nonlinear forcing."""
    t = np.linspace(0, 60, 201)
    drive = np.sin((0.30 + 0.05 * index) * t)
    load = np.cos(0.37 * t + 0.7 * index) + 0.26 * np.sin(0.75 * t)
    factor = 32
    dense = np.linspace(t[0], t[-1], factor * (len(t) - 1) + 1)
    force = 0.32 * np.interp(dense, t, drive) + 0.42 * np.interp(dense, t, load) ** 3
    system = ([[-0.4, -0.5], [0.25, 0.0]], [[1.0], [0.0]], [[1.0, 0.0]], [[0.0]])
    _, y, _ = lsim(system, force, dense, X0=[0.1 * index, 0.0])
    return {
        "trajectory_id": f"train_{index:03}",
        "time": t.tolist(),
        "external_inputs": {"drive": drive.tolist()},
        "auxiliaries": {"load": load.tolist()},
        "targets": {"position": y[::factor].tolist()},
        "fixed_covariates": {},
    }


def task(root):
    quote = "Accumulation of displacement opposes the drive. Load may be nonlinear."
    prompt = "A. Task\n- " + quote + "\nB. Other"
    roles = B.task.model_dump(mode="json")
    noise = law() | {"post_start_errors": "none", "target_sd": {"position": 0.0}}
    rows = [instrument(i) for i in range(3)]
    train = {"name": "train", "rows": rows, "fingerprint": content_sha256(rows)}
    packet = root / ("packet_" + content_sha256([prompt, roles, noise, train])[:16])
    packet.mkdir()
    (packet / "proposer_prompt.txt").write_text(prompt)
    for name, obj in (("observation", noise), ("task", roles), ("train", train)):
        seal(packet / (name + ".json"), obj)
    spec = reading("accumulated_opposition")
    spec["L2"].update(quote=quote, explanation="An internal accumulator opposes drive.")
    request = root / "request.json"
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
    return packet, request


def test_revised_graph_can_win_without_an_extra_start(tmp_path, monkeypatch):
    """An integration test of wiring and selection, never an LLM quality test."""
    requested = []

    def scripted(body):
        status, delay, reply = response(body)
        data = json.loads(body["messages"][1]["content"])
        requested.append(body["seed"])
        if "training" in data:
            assert any(
                c["kind"] == "accumulated_opposition" and c["status"] != "consistent"
                for c in data["training"]["binding_checks"]
            )
            answer = {
                "hidden": [{"initial": "zero", "role": "integrated displacement"}],
                "processes": [
                    process("y1", "u1"),
                    process("y1", "u2") | {"b": "u2", "c": "u2"},
                    process("y1", "y1") | {"sign": "-"},
                    process("y1", "z1") | {"sign": "-"},
                    process("z1", "y1"),
                ],
                "hypothesis": "An integrated state opposes motion.",
            }
            reply["choices"][0]["message"]["content"] = json.dumps(answer)
        return status, delay, reply

    monkeypatch.setattr(collect, "post", scripted)
    dest = tmp_path / "run"
    args = (*task(tmp_path), dest)
    opts = {"model": "gpt-oss-120b", "iterative": True}
    result = runner.run(*args, live=True, **opts)
    assert result["charged"] == 40 and result["extra_starts"] == 20
    record = p.load(dest / "result.json", result[p.SEAL])
    a, b = record["language"]["revision_invitations"]
    assert a["status"] == "invited" and b["status"] == "no_actionable_graph"
    assert result["forecast"] in a["slots"]
    assert result["full_formal_support"] and result["training_nmse"] < 1e-5
    assert record["strategies"]["revision"]["changes"]["protected"]
    assert result == runner.run(*args, verify=True, **opts)
    assert requested == [617, 829, 1063, 1237, 5001]
