"""Fit exactly the sealed invitations and retain every arm, including ties."""

from __future__ import annotations

from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import deploy, runner
from scripts.model_discovery import forecast
from scripts.verification_feedback import revise

from . import batch, screening


def accepted(transfer: Path, digest: str) -> dict:
    """Verify signed-off transfers. No access to a generation service."""
    reply = batch.receive(transfer / "jobs" / (digest + ".json"), digest)
    return {
        "timing": p.digest(reply["timing"]),
        "replies": reply[p.SEAL],
        "source": Path(reply["path"]),
    }


def compete(
    screen: screening.Screen,
    transfer: Path,
    prefix: str,
    *,
    reversed_order: bool = False,
) -> str:
    """At most one draw per profile. Closed branches share the relevant library arm."""
    dest = screen.home
    doc = ids.read(dest / "prefix.json", prefix)
    if (
        screen.plan != doc["plan"]
        or screen.tier != doc["tier"]
        or screen.broaden != doc["broaden"]
    ):
        raise ValueError("Changed evidence")
    broad = screen.broaden
    profiles = screen.parent.profiles()
    invite = screen.view is not None and screen.view.site is not None
    if doc["profiles"] != profiles or set(doc["jobs"]) != (
        set(profiles) if invite else set()
    ):
        raise ValueError("Incomplete or substituted roster")
    choices = {k: {"file": k, "model": v} for k, v in doc["controls"].items()}
    journals = {}
    for label in sorted(profiles, reverse=reversed_order):
        usual = choices["library"]
        expanded = choices.get("broad_library", usual)
        if invite:
            job = doc["jobs"][label]
            record = accepted(transfer, job)
            path = record.pop("source")
            profile = profiles[label]
            reply = (path, record["replies"])
            dialog = runner._dialogue(
                dest / "conversations" / label,
                profile,
                screen.parent.base,
                screen.verify,
                False,
                None if screen.verify else reply,
            )
            value = screen.view.propose(dialog)
            turn = value["language"]
            if turn["plan"] != job or turn["replies"] != record["replies"]:
                raise ValueError("Changed dialogue")
            stem = "response." + label
            expanded = {"file": stem, "model": screen.policy(stem, value)}
            if screen.tier == "standard":
                usual = expanded
            journals[label] = record | {"job": job}
        choices["standard." + label] = usual
        if broad:
            choices["expanded." + label] = expanded
    return screen.save(
        "choices",
        {
            "prefix": prefix,
            "code": ids.sha(Path(__file__)),
            "choices": choices,
            "journals": journals,
        },
    )


def read_choices(home: Path, pin: str) -> dict:
    """Check that no row of the decision lock has been substituted for another."""
    doc = ids.read(home / "choices.json", pin)
    if doc["code"] != ids.sha(Path(__file__)):
        raise ValueError("Different comparison code")
    prefix = ids.read(home / "prefix.json", doc["prefix"])
    if prefix["plan"] != doc["plan"]:
        raise ValueError("Incompatible decisions")
    result = {}
    for arm, ref in doc["choices"].items():
        name = ref["file"]
        if name not in prefix["controls"] and name not in {
            "response." + k for k in prefix["jobs"]
        }:
            raise ValueError("Unknown alternative")
        run = ids.read(home / (name + ".json"), ref["model"])
        if run["plan"] != doc["plan"] or run["arm"] != name:
            raise ValueError("Unexpected intervention")
        result[arm] = run
    return result


def issue(
    parent: screening.Ancestor,
    home: Path,
    pin: str,
    questions: dict,
    output: Path,
    *,
    verify: bool = False,
) -> dict:
    """Only the precommitted curves, common clocks and measured starts are allowed."""
    t = parent.problem.data
    cases = forecast.validate(t.brief, parent.packet, questions)
    arms = read_choices(home, pin)
    results = {}
    cache = {}
    for label in sorted(arms, reverse=verify):
        run = arms[label]
        if run["parent"] != parent.pin or run["packet"] != parent.packet:
            raise ValueError("Different packet or parent")
        model = run[ids.DIGEST]
        if model not in cache:
            responses = {
                s: {
                    "design": ids.content_hash(cases[s]),
                    "forecast": deploy.answer(t, run, cases[s]),
                }
                for s in sorted(cases, reverse=verify)
            }
            record = {
                "model": model,
                "questions": ids.content_hash(questions),
                "responses": responses,
                "runtime": ids.sha(Path(deploy.__file__)),
            }
            dest = output / model
            tag = revise.record(dest, "forecasts", record, verify)
            cache[model] = {
                "model": model,
                "receipt": tag,
                "sha256": ids.sha(dest / "forecasts.json"),
            }
        results[label] = cache[model]
    return results
