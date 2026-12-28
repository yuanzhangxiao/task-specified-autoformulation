"""One public training task, a cited reading and optional untrusted sketch responses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from scripts.feedback_paths import campaign, questions
from scripts.feedback_paths.public import Brief
from scripts.flow_verifier import engine, verify
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.hypothesis_expansion import delivery
from scripts.independent_verifier import training
from scripts.latent_hybrid import worker


@dataclass(frozen=True)
class Problem:
    data: training.Training
    context: verify.Context
    records: tuple[dict, ...]
    identity: dict


def question(brief: Brief, seed: int) -> dict:
    """Regenerate the public-only question. Bind a reply to the exact request."""
    return delivery.request(
        questions.packet(brief, seed), seed, "direct", "proposal", cap=1760
    )


def sketches(brief: Brief, replies: list) -> tuple[dict, ...]:
    """Record failed invitations. Re-parse every answer with the public grammar."""
    if not isinstance(replies, list) or len(replies) not in (
        0,
        len(questions.SKETCHES),
    ):
        raise ValueError("Expected no sketches or one response per question")
    seen = set()
    records = []
    for item in replies:
        ids.exact(item, {"seed", "request", "answer"})
        seed = item["seed"]
        if type(seed) is not int or seed not in questions.SKETCHES or seed in seen:
            raise ValueError("Unexpected or repeated sketch seed")
        if item["request"] != worker.digest(question(brief, seed)):
            raise ValueError("Sketch request does not match public text and roles")
        seen.add(seed)
        answer = campaign.decode(
            {
                "finish": "stop",
                "content": json.dumps(
                    item["answer"], ensure_ascii=False, allow_nan=False
                ),
            },
            brief,
            seed,
        )
        records.append({"seed": seed, "request": item["request"], **answer})
    return tuple(sorted(records, key=lambda r: r["seed"]))


def files(packet: Path) -> dict:
    if (
        packet.is_symlink()
        or not packet.is_dir()
        or {p.name for p in packet.iterdir()} != training.FILES
        or any(p.is_symlink() or not p.is_file() for p in packet.iterdir())
    ):
        raise ValueError("Expected a public training packet of four regular files")
    return {p.name: ids.sha(p) for p in packet.iterdir()}


def fingerprint(packet: Path, request: Path) -> dict:
    if (
        request.is_symlink()
        or not request.is_file()
        or request.stat().st_size > 2_000_000
    ):
        raise ValueError("Expected a bounded regular interpretation request")
    return {"training": files(packet), "request": ids.sha(request)}


def load(packet: Path, request: Path) -> Problem:
    """Reject fitted parents, hidden answers and contracts outside this constructor."""
    identity = fingerprint(packet, request)
    obj = read_json(request)
    ids.exact(obj, {"version", "packet", "reading", "limits", "sketches"})
    if (
        type(obj["version"]) is not int
        or obj["version"] != 1
        or obj["packet"] != packet.name
        or not isinstance(obj["limits"], list)
        or not isinstance(obj["reading"], dict)
    ):
        raise ValueError("Expected a matched public construction request")
    data = training.receive(packet)
    brief = data.brief
    if (
        data.noisy
        or not data.measured.all()
        or brief.task.initialization != "common_hidden_preparation"
        or not brief.u
        or not 1 <= len(brief.y) <= 2
    ):
        raise ValueError(
            "Need dense clean driven data, 1-2 targets and shared hidden starts"
        )
    brief.clauses()  # Check support for every formal path.
    ctx = engine.context(
        data, obj["reading"], read_seal(packet / "observation.json"), obj["limits"]
    )
    records = sketches(brief, obj["sketches"])
    if identity != fingerprint(packet, request):
        raise ValueError("Changed training inputs")
    return Problem(data, ctx, records, identity)
