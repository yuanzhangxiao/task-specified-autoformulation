"""Apply one protected function-search policy to any compatible public problem.

Run the unchanged deterministic library first. Transfer at most one sealed
function request to the configured collector. This module never sends requests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _source_identity
from scripts.discovery_llm import protocol as p
from scripts.discovery_llm.dialogue import Waiting
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import deploy, exchange, runner, trials
from scripts.graph_release import locks
from scripts.independent_verifier import training
from scripts.model_discovery import fit, forecast, inputs
from scripts.scratch_transfer import issue
from scripts.scratch_transfer.training import screen_at
from scripts.verification_feedback import revise

from . import arms, directions, enrollment, opportunity, routes

KIND = "protected-search-1"


def sources():
    return {
        "original": runner.sources(),
        "method": enrollment.version(),
        "single": ids.sha(Path(__file__)),
    }


def _start(ledger, where, winner, kind, reply, previous):
    """Execute exactly one branch of the study, charging no unused controls."""
    if kind is None:
        return [], None
    t = ledger.problem.data
    if kind in ("restart", "graph"):
        edits = (
            routes.shortlist(t, where)
            if where.details["diagnostic"] == "missing_route"
            else None
        )
        if kind == "graph" and edits is None:
            raise ValueError("No input-route evidence")
        starts = routes.numerical(t, winner)
        rows = (
            edits
            if kind == "graph"
            else starts[: len(edits)]
            if edits is not None
            else starts
        )
        return [
            routes._attempt(ledger, where, v, kind, i) for i, v in enumerate(rows)
        ], None
    ops = reply["draws"][0]["operations"] if reply else []
    ranking = directions.nominate(where.site, previous, ops)
    chosen = ranking["alternative"] if kind == "language" else ranking["control"]
    slots = []
    for i, v in enumerate(chosen):
        source = v["source"]
        position = i if source == "language" else ranking["control"].index(v)
        candidate = ledger.attempt(
            f"extra-{source}-{position}",
            source,
            where.anchor,
            where.protections,
            directions.addition(where.site, v),
        )
        slots.append(candidate | {"nomination": v})
    return slots, ranking


def _receive(dest, profile, record, where, kind, screen, base, reply, verify, brief):
    if kind != "language":
        if reply or (dest / "language").exists():
            raise ValueError("No function turn at this stage")
        return None
    if not profile:
        raise ValueError("Provide the model for the function question")
    evidence = where.evidence or record["evidence"]
    question = exchange.invitation(brief, profile, screen, evidence)
    dialog = runner._dialogue(dest, profile, base, verify, False, reply)
    return exchange.ask(dialog, question)


def continue_fit(
    packet: Path,
    request: Path,
    base: Path,
    library: Path,
    pin: str,
    dest: Path,
    *,
    mode="protected",
    model=None,
    repetition=None,
    reply=None,
    verify=False,
) -> dict:
    """Continue a sealed deterministic library. No graphs are solicited from an LLM."""
    if mode not in arms.ADDITIONAL or any(
        dest.resolve().is_relative_to(w.resolve())
        or w.resolve().is_relative_to(dest.resolve())
        for w in (base, library, packet)
    ):
        raise ValueError("Choose a known policy and a separate output directory")
    fit.workspace(packet, dest, verify, "result.json")
    previous = ids.read(library / "result.json", pin)
    if previous["mode"] != "library" or previous["language"]:
        raise ValueError("A completed library control is required")
    base_pin = previous["parent"]
    graph = ids.read(base / "result.json", base_pin)
    if "language" in graph and graph["language"]["policy"] != "static":
        raise ValueError("Use algorithmic graph revision")
    if (
        runner.expand(
            packet, request, base, base_pin, library, mode="library", verify=True
        )[ids.DIGEST]
        != pin
    ):
        raise ValueError("Library differs on replay")
    problem = inputs.load(packet, request)
    original = screen_at(library, previous)
    where = opportunity.review(problem, previous, original)
    kind = arms.groups(where.details)[mode]
    profile = None
    if kind == "language":
        profile = runner._profile(graph, "auto", model, repetition)
    config = {
        "kind": KIND,
        "mode": mode,
        "identity": problem.identity,
        "library": pin,
        "profile": profile,
        "parent": base_pin,
    }
    with _lock(dest):
        locked = verify or (dest / "result.json").exists()
        if locked and (reply or not (dest / "plan.json").is_file()):
            raise ValueError("Use the saved reply when verifying a completed fit")
        code = sources()
        plan = locks.pin(dest, config, code)
        screen = revise.record(
            dest,
            "screen",
            {"plan": plan, "details": where.details, "evidence": where.evidence},
            locked,
        )
        try:
            response = _receive(
                dest,
                profile,
                original,
                where,
                kind,
                screen,
                graph,
                reply,
                locked,
                problem.data.brief,
            )
        except Waiting as wait:
            return {
                "status": "awaiting_responses",
                "stage": "function",
                "plan": str(wait.path),
                "plan_sha256": wait.pin,
                "mode": mode,
                "screen": screen,
            }
        assignment = revise.record(
            dest,
            "assignment",
            {
                "screen": screen,
                "plan": plan,
                "reply": response["replies"] if response else None,
            },
            locked,
        )
        ledger = trials.Ledger(problem, dest, assignment, locked)
        slots, ranking = _start(
            ledger, where, previous["selected"], kind, response, previous["slots"]
        )
        result = arms._arm(previous["selected"], previous["covered"], slots, response)
        if sources() != code or inputs.fingerprint(packet, request) != problem.identity:
            raise ValueError("Training inputs or code changed")
        common = {
            k: previous[k]
            for k in ("inputs", "settings", "packet", "keys", "covered", "residuals")
        }
        body = (
            common
            | result
            | {
                "mode": mode,
                "plan": plan,
                "parent": pin,
                "kind": KIND,
                "assignment": assignment,
                "screen": screen,
                "group": kind,
                "terms": ranking,
                "gate": {
                    "ordinary": previous["gate"],
                    "scope": where.details["scope"],
                    "diagnostic": where.details["diagnostic"],
                },
                "language": response,
                "trials": slots,
                "physical_identity": "unestablished",
            }
        )
        tag = revise.record(dest, "result", body, locked)
        value = ids.read(dest / "result.json", tag)
        detail = runner.explain(problem.data.brief, value)
        interpretation = revise.record(dest, "interpretation", detail, verify)
        return {
            "status": "complete",
            ids.DIGEST: tag,
            "interpretation": interpretation,
            "scope": where.details["scope"],
            "group": kind,
            "changed": result["changed"],
            "extra": result["extra"],
            "supported": result["supported"],
            "training_nmse": detail.get("training_nmse"),
        }


def predict(packet: Path, root: Path, pin: str, request: dict, *, reverse=False):
    """A schedule-only forecast. Verify public packet identity before every use."""
    data = ids.read(root / "result.json", pin)
    plan = ids.read(root / "plan.json", data["plan"])
    t = training.receive(packet)
    if (
        data["kind"] != KIND
        or plan["code"] != sources()
        or plan["source"] != _source_identity()
        or data["inputs"]["training"] != inputs.files(packet)
        or data["packet"] != packet.name
        or data["keys"] != t.brief.keys
        or data["settings"] != locks.plain(t.data.info)
    ):
        raise ValueError("Wrong packet or model implementation")
    questions = forecast.validate(t.brief, packet.name, request)
    answers = {
        k: {
            "design": ids.content_hash(questions[k]),
            "forecast": deploy.answer(t, data, questions[k]),
        }
        for k in sorted(questions, reverse=reverse)
    }
    output = {
        "model": pin,
        "questions": ids.content_hash(request),
        "responses": answers,
        "runtime": ids.sha(Path(__file__)),
    }
    issue._check(t.brief, request, output, pin)
    issue._matched(data["selected"], answers)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    phases = parser.add_subparsers(dest="action", required=True)
    train = phases.add_parser("continue", allow_abbrev=False)
    for key in ("packet", "request", "base", "library"):
        train.add_argument(key, type=Path)
    train.add_argument("pin")
    train.add_argument("dest", type=Path)
    train.add_argument("--mode", choices=arms.ADDITIONAL, default="protected")
    train.add_argument("--model", choices=sorted(p.MODELS))
    train.add_argument("--repetition", type=int)
    train.add_argument("--reply", nargs=2, metavar=("RESPONSES", "DIGEST"))
    train.add_argument("--verify", action="store_true")
    serve = phases.add_parser("forecast", allow_abbrev=False)
    serve.add_argument("packet", type=Path)
    serve.add_argument("root", type=Path)
    serve.add_argument("pin")
    serve.add_argument("schedules", type=Path)
    serve.add_argument("dest", type=Path)
    serve.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    if a.action == "continue":
        result = continue_fit(
            a.packet,
            a.request,
            a.base,
            a.library,
            a.pin,
            a.dest,
            mode=a.mode,
            model=a.model,
            repetition=a.repetition,
            reply=(Path(a.reply[0]), a.reply[1]) if a.reply else None,
            verify=a.verify,
        )
    else:
        if any(
            a.dest.resolve().is_relative_to(x.resolve()) for x in (a.root, a.packet)
        ):
            raise ValueError("Use a separate forecast directory")
        value = predict(a.packet, a.root, a.pin, p.read(a.schedules), reverse=a.verify)
        result = {"forecasts": revise.record(a.dest, "forecasts", value, a.verify)}
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
