"""Optional hosted entry point using the frozen numerical and scientific machinery."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.model_discovery import explain, fit, inputs, pipeline
from scripts.verification_feedback import revise

from . import feedback, questions
from . import protocol as p
from .dialogue import Dialogue, Waiting


def sources() -> dict:
    """Bind the new acquisition policy separately from the frozen solver identity."""
    return {f.name: ids.sha(f) for f in sorted(p.HERE.glob("*.py"))} | {
        p.CONFIG.name: ids.sha(p.CONFIG)
    }


def plan(packet: Path, path: Path, model: str, repetition: int = 0) -> dict:
    """Pre-stage the public-only questions without a training or fitting dependency."""
    if path.resolve().is_relative_to(packet.resolve()):
        raise ValueError("Write the plan outside the packet")
    obj = questions.invitation(questions.public(packet), p.profile(model, repetition))
    pin = p.save(path, obj)
    return {"plan": str(path), p.SEAL: pin, "invitations": len(obj["jobs"])}


def attribution(problem: inputs.Problem, decision: dict, dialog: Dialogue) -> dict:
    """Link matching hypotheses to their true draw, independently of graph ancestry."""
    all_records = replace(problem, records=tuple(dialog.records))
    result = {}
    for name, strategy in decision["strategies"].items():
        row = strategy["selected"][strategy["forecast"]]
        result[name] = {
            "selected": strategy["forecast"],
            "source_slots": strategy["source_slots"],
            "matching_sketches": explain.hypotheses(all_records, row["fit"]),
        }
    return result


def _fit(
    problem: inputs.Problem,
    packet: Path,
    request: Path,
    root: Path,
    dialog: Dialogue,
    iterative: bool,
    controls: bool,
) -> dict:
    verify = dialog.verify
    engine = pipeline.sources()
    method = sources()
    order = "llm_feedback" if iterative else "static"
    config = problem.identity | {
        "version": 2,
        "order": order,
        "controls": controls,
        "language": dialog.profile,
        "adapter": method,
    }
    # Keep the numerical code in its original field for discover forecast and review.
    pin = locks.pin(root, config, engine)
    offers = dialog.ask(problem.data.brief, 0)
    if not iterative and dialog.received:
        raise ValueError("Unexpected additional reply for fixed revision")
    augmented = replace(problem, records=offers)
    pool = fit.start(augmented, packet, request, root / "initial", verify=verify)
    base = revise.record(
        root,
        "provider",
        {"plan": pin, "pool": pool[p.SEAL], "initial": dialog.log[0]},
        verify,
    )
    if iterative:
        decision = feedback.decide(augmented, pool, root, base, dialog, verify)
    else:
        decision = pipeline.decide(augmented, pool, root, base, controls, order, verify)
    dialog.check()
    if (
        inputs.fingerprint(packet, request) != problem.identity
        or sources() != method
        or pipeline.sources() != engine
    ):
        raise ValueError("Changed source or training identity")
    nominations = ids.read(root / "initial/nominations.json", pool["nominations"])
    # Some frozen provenance tags say "qwen" even when a different service
    # produced the sketch. Map those tags only after all optimization decisions.
    roles = {"qwen": "initial_sketch", "qwen_edit": "edited_sketch"}
    language = {
        "profile": dialog.profile,
        "initial_invitations": nominations.get("positional", {}).get("sketches", []),
        "revision_invitations": decision["strategies"]
        .get(pipeline.MAIN, {})
        .get("revision_invitations", []),
        "initial_sources": {
            key: roles.get(x["origin"], x["origin"])
            for key, x in nominations["slots"].items()
        },
        "policy": order,
        "turns": dialog.log,
        "initial": base,
        "adapter": method,
        "attempts": sum(d["attempts"] for t in dialog.log for d in t["draws"]),
        "attribution": attribution(problem, decision, dialog),
    }
    result = {
        "plan": pin,
        "inputs": problem.identity,
        "packet": packet.name,
        "keys": problem.data.brief.keys,
        "settings": problem.data.data.info,
        "pool": pool[p.SEAL],
        "charged": pool["charged"],
        "eligible": pool["eligible"],
        "numerical_calls": sum(x["calls"] for x in pool["costs"].values()),
        "sketch_requests": len(dialog.records),
        "language": language,
        "covered": problem.context.program.covered,
        "residuals": pipeline.citations(problem),
        "physical_identity": "unestablished",
        **decision,
    }
    tag = revise.record(root, "result", result, verify)
    return ids.read(root / "result.json", tag)


def run(
    packet: Path,
    request: Path,
    dest: Path,
    *,
    model: str,
    repetition: int = 0,
    iterative: bool = False,
    replies: tuple[tuple[Path, str], ...] = (),
    live: bool = False,
    verify: bool = False,
    controls: bool = False,
) -> dict:
    """Advance until finished or paused for an externally collected response bundle."""
    if (live and verify) or (iterative and controls) or (replies and (live or verify)):
        raise ValueError("Incompatible collection, verification or control modes")
    fit.workspace(packet, dest, verify, "result.json")
    problem = inputs.load(packet, request)
    if problem.records:
        raise ValueError("Hosted discovery requires an empty sketches list")
    dialog = Dialogue(dest / "language", p.profile(model, repetition), verify, live)
    for path, pin in replies:
        dialog.receive(path, pin)
    with _lock(dest):
        try:
            result = _fit(problem, packet, request, dest, dialog, iterative, controls)
        except Waiting as wait:
            return {
                "status": "awaiting_responses",
                "model": model,
                "repetition": repetition,
                "turn": len(dialog.log),
                "plan": str(wait.path),
                "plan_sha256": wait.pin,
            }
    # The original interpretation remains reproducible from the empty base request.
    # Untrusted language hypotheses are attached separately to result.language.
    tag = explain.run(packet, request, dest, result[p.SEAL], verify=verify)
    return pipeline.summary(result) | {
        "interpretation": tag,
        "model": model,
        "repetition": repetition,
        "policy": result["language"]["policy"],
        "sketch_requests": result["sketch_requests"],
        "attempts": result["language"]["attempts"],
    }
