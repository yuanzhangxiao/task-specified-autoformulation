"""A synthetic instrument with no archive or prior model."""

import json
import re
from dataclasses import asdict, replace

import pytest

from scripts.feedback_paths import nominate, questions
from scripts.graph_release import locks
from scripts.latent_hybrid import worker
from scripts.model_discovery import construct, inputs
from tests.test_feedback_paths_graph import process
from tests.test_flow_verifier_public import example
from tests.test_verification_feedback_revise import setup


def fresh(root, make=setup):
    packet, spec, dest = make(root)
    raw = json.loads(spec.read_text())
    del raw["trials"]
    spec.write_text(json.dumps(raw | {"sketches": []}))
    return packet, spec, dest


def sketches(brief):
    ans = {
        "hypothesis": "A spring stretches.",
        "hidden": [{"role": "stretch", "initial": "zero"}],
        "processes": [process("z1", "u1"), process("y1", "z1")],
    }
    return [
        {
            "seed": i,
            "request": worker.digest(inputs.question(brief, i)),
            "answer": ans.copy(),
        }
        for i in questions.SKETCHES
    ]


def test_sketch_and_empty_search_inputs(tmp_path):
    p, s, _ = fresh(tmp_path)
    problem = inputs.load(p, s)
    raw = json.loads(s.read_text())
    b = problem.data.brief
    a = sketches(b)
    a[2]["answer"]["truth"] = True
    a[3]["answer"]["processes"] = [process("y1", "u1")]
    s.write_text(json.dumps(raw | {"sketches": list(reversed(a))}))
    h = inputs.load(p, s)
    out = construct.nominate_all(h)
    assert [v["status"] for v in out["positional"]["sketches"]] == [
        "invited",
        "duplicate",
        "invalid",
        "rejected",
    ]
    _, jobs, controls = nominate.deterministic(b, h.data.data, None)
    q, sel, checks = nominate.hybrid(b, jobs, controls, list(h.records))
    assert out["positional"]["sketches"] == checks
    assert locks.plain({k: asdict((jobs | q)[k]) for k in sel}) == {
        k: v for k, v in out["slots"].items() if not k.startswith("j")
    }
    assert len(out["slots"]) == 40
    assert all("initial" not in v for v in out["slots"].values())
    assert construct.nominate_all(problem)["positional"]["sketches"] == []
    a[0]["request"] = "unrelated"
    with pytest.raises(ValueError, match="public text"):
        inputs.sketches(b, a)
    with pytest.raises(ValueError, match="one response"):
        inputs.sketches(b, a[1:])
    with pytest.raises(ValueError, match="repeated"):
        inputs.sketches(b, [a[1]] * 4)


def test_opaque_roles_and_training_boundaries(tmp_path):
    packet, s, _ = fresh(tmp_path)
    old = inputs.load(packet, s)
    b = old.data.brief
    renamed = {v: f"other_{k}" for k, v in b.keys.items()}
    other = type(b.task).model_validate(
        json.loads(
            re.sub(
                r"\b(?:" + "|".join(renamed) + r")\b",
                lambda m: renamed[m[0]],
                b.task.model_dump_json(),
            )
        )
    )
    rows = [
        {
            k: (
                {renamed.get(n, n): a for n, a in v.items()}
                if isinstance(v, dict)
                else v
            )
            for k, v in r.items()
        }
        for r in old.data.rows
    ]
    new = replace(old, data=type(old.data).prepare(replace(b, task=other), rows))
    assert construct.nominate_all(old) == construct.nominate_all(new)
    payload = json.loads(s.read_text())
    for bad in ({"trials": {}}, {"test": []}, {"version": True}, {"packet": "other"}):
        s.write_text(json.dumps(payload | bad))
        with pytest.raises(ValueError):
            inputs.load(packet, s)
    s.write_text(json.dumps(payload))
    (packet / "answer").write_text("unexpected")
    with pytest.raises(ValueError, match="four"):
        inputs.load(packet, s)


def test_no_silent_switch_from_noisy_packet(tmp_path):
    p, s, _ = fresh(tmp_path, example)
    with pytest.raises(ValueError, match="dense clean"):
        inputs.load(p, s)
