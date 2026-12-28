"""Build the same public sketch questions for all producers and decode final text."""

from __future__ import annotations

import json
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.research.formal_task import Task
from scripts.feedback_paths import campaign, questions
from scripts.feedback_paths.public import Brief
from scripts.model_discovery import inputs

from . import collect
from . import protocol as p

REVISION = """
Revise the supplied fitted graph. The additional JSON is numerical training
evidence from the same task. Equations use normalized coordinates. Errors
at observed extrema and the final sample are prediction minus observation
in training standard deviations. RMS values measure the size of those misses.
Preserve the protected findings, address actionable gaps and avoid repeating
failed structures. A previous offer lists its typed structure when legal.
The two starts of an invited offer have source hosted_revision. Unresolved
evidence is not proof that an equation is wrong.
Return one complete replacement graph, not code, coefficients or a patch.
"""


def public(packet: Path) -> Brief:
    """Read only the two public descriptions, even if training is not present."""
    prompt, task = packet / "proposer_prompt.txt", packet / "task.json"
    allowed = {"proposer_prompt.txt", "task.json"}
    files = {file.name for file in packet.iterdir()}
    if (
        packet.is_symlink()
        or files not in (allowed, allowed | {"observation.json", "train.json"})
        or any(x.is_symlink() or not x.is_file() for x in packet.iterdir())
    ):
        raise ValueError("Expected only regular public inputs")
    return Brief(prompt.read_text(), Task.model_validate(read_seal(task)))


def invitation(
    brief: Brief,
    profile: dict,
    *,
    turn: int = 0,
    previous: str | None = None,
    evidence: dict | None = None,
) -> dict:
    """An initial turn depends on the public prompt and typed roles alone."""
    if (turn == 0) != (evidence is None):
        raise ValueError("Unexpected feedback for this turn")
    if sorted(questions.SKETCHES) != p.SPEC["slots"]:
        raise ValueError("Changed sketch templates")
    jobs = []
    for slot in p.slots(turn):
        template = slot if not turn else p.SPEC["slots"][0]
        source = inputs.question(brief, template)
        messages = source["messages"]
        if turn:
            data = json.loads(messages[1]["content"])
            messages = [
                {
                    "role": "system",
                    "content": questions.INTRO + questions.SKETCH + REVISION,
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        data | {"training": evidence},
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                },
            ]
        schema = source["response_format"]["json_schema"]["schema"]
        request = p.body(profile, slot, messages, schema)
        for key in ("n", "temperature", "max_tokens", "response_format"):
            if p.digest(source[key]) != p.digest(request[key]):
                raise ValueError("Changed sketch settings")
        jobs.append({"slot": slot, "body": request})
    plan = {
        "profile": profile,
        "turn": turn,
        "previous": previous,
        "worker": p.transport_code(),
        "public": p.digest([brief.text, brief.task.model_dump(mode="json")]),
        "jobs": jobs,
    }
    p.validate(plan)
    return plan


def decode(brief: Brief, plan: dict, batch: dict) -> tuple[dict, ...]:
    """Use the actual finish reason and the existing restricted graph grammar."""
    collect.check_batch(plan, batch)
    records = []
    for draw in batch["draws"]:
        slot = draw["slot"]
        schema_slot = slot if not plan["turn"] else p.SPEC["slots"][0]
        reply = draw["attempts"][-1]["reply"]
        answer = campaign.decode(reply, brief, schema_slot)
        records.append({"seed": slot, "request": draw["request"], **answer})
    return tuple(records)
