"""Apply only the combined policy after a completed standalone routed search.

The training stage is offline. Forecasting needs the public training packet and
the deployment directory, but no source construction pool or response cache.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _source_identity
from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.independent_verifier import training
from scripts.model_discovery import fit, inputs
from scripts.protected_functions import single as previous
from scripts.scratch_transfer.training import screen_at
from scripts.verification_feedback import revise

from . import backup, deploy, issue, menu, models, solver, study

KIND = "combined-continuation-1"


def sources():
    return {
        "combined": study.version(),
        "single": ids.sha(Path(__file__)),
        "routed": p.digest(previous.sources()),
    }


def _read(packet, request, base, library, routed, pin):
    prior = ids.read(routed / "result.json", pin)
    plan = ids.read(routed / "plan.json", prior["plan"])
    if prior["mode"] != "routed" or prior["kind"] != previous.KIND:
        raise ValueError("Expected an existing routed result")
    profile = plan["config"]["profile"] or {}
    verified = previous.continue_fit(
        packet,
        request,
        base,
        library,
        prior["parent"],
        routed,
        mode="routed",
        model=profile.get("model"),
        repetition=profile.get("repetition"),
        verify=True,
    )
    if verified.get(ids.DIGEST) != pin:
        raise ValueError("Routed search did not replay")
    problem = inputs.load(packet, request)
    old = ids.read(library / "result.json", prior["parent"])
    original = ids.read(base / "result.json", old["parent"])
    pool = ids.read(base / "initial/pool.json", original["pool"])
    return problem, pool, prior, menu.commitments(screen_at(library, old), old)


def describe(t, route):
    """Numerical substitutes have no mechanism assignment."""
    primary = route["selected"]
    return {
        "primary": route["primary"],
        "supported": route["supported"],
        "physical_identity": "unestablished",
        "roles": t.brief.keys,
        "scaling": locks.plain(t.data.info),
        "equations": models.equations(t.brief, primary),
        "size": list(solver.size(primary)) if primary else None,
        "training_nmse": primary["result"]["loss"] if primary else None,
        "fallback_order": [*backup.verify(route), "persistence"],
        "fallback_support": False,
    }


def _separate(dest, *origins):
    if any(
        dest.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(dest.resolve())
        for p in origins
    ):
        raise ValueError("Use a separate output directory")


def continue_fit(
    packet: Path,
    request: Path,
    base: Path,
    library: Path,
    routed: Path,
    pin: str,
    dest: Path,
    *,
    verify=False,
):
    """One three-slot extension. No held schedules or extra language requests."""
    _separate(dest, packet, request, base, library, routed)
    fit.workspace(packet, dest, verify, "result.json")
    problem, pool, prior, keep = _read(packet, request, base, library, routed, pin)
    code = sources()
    config = {
        "kind": KIND,
        "routed": pin,
        "packet": packet.name,
        "inputs": problem.identity,
    }
    with _lock(dest):
        locked = verify or (dest / "result.json").exists()
        plan = locks.pin(dest, config, code)
        search = solver.Search(problem, dest, plan, locked)
        report, policies = study.compare(
            search, pool, prior["selected"], keep, single=True
        )
        roll = policies["combined"]
        if report["parent"] != backup.name(prior["selected"]) or (
            prior["supported"] and not roll["supported"]
        ):
            raise ValueError("Mismatched ancestor or lost required evidence")
        proof = revise.record(dest, "assessment", report, locked)
        payload = {"specification": config, "plan": plan, "assessment": proof, **roll}
        description = describe(problem.data, roll)
        if code != sources() or inputs.fingerprint(packet, request) != problem.identity:
            raise ValueError("Input or source changed during the fit")
        note = revise.record(dest, "description", description | {"plan": plan}, locked)
        result = revise.record(dest, "result", payload | {"description": note}, locked)
    return {
        "model": result,
        "description": note,
        "training_nmse": description["training_nmse"],
        "supported": description["supported"],
        "nonlinear": report["panel"].get("physical", {}),
        "archive_size": len(report["archive"]),
        "numerical": report["numeric"]["status"],
        "linear": report["numeric"]["work"],
    }


def predict(packet: Path, root: Path, pin: str, question: dict, *, reverse=False):
    """Validate public identity and every failure before returning a single route."""
    model = ids.read(root / "result.json", pin)
    plan = ids.read(root / "plan.json", model["plan"])
    config = model["specification"]
    if (
        config != plan["config"]
        or config["kind"] != KIND
        or model["mode"] != "combined"
        or plan["source"] != _source_identity()
        or plan["code"] != sources()
        or config["inputs"]["training"] != inputs.files(packet)
        or config["packet"] != packet.name
    ):
        raise ValueError("Incompatible model, training packet or implementation")
    t = training.receive(packet)
    description = ids.read(root / "description.json", model["description"])
    if description["plan"] != model["plan"] or any(
        description[k] != v for k, v in describe(t, model).items()
    ):
        raise ValueError("Mismatch in equation description")
    answers, rejections = deploy.batch(t, packet.name, model, question, reverse)
    issue.check(t.brief, packet.name, question, model, answers, rejections)
    return {
        "model": pin,
        "questions": ids.content_hash(question),
        "responses": answers,
        "rejected": rejections,
        "runtime": ids.sha(Path(__file__)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    phases = parser.add_subparsers(dest="action", required=True)
    train = phases.add_parser("continue", allow_abbrev=False)
    for n in ("packet", "request", "base", "library", "routed"):
        train.add_argument(n, type=Path)
    train.add_argument("pin")
    train.add_argument("dest", type=Path)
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
            a.routed,
            a.pin,
            a.dest,
            verify=a.verify,
        )
    else:
        _separate(a.dest, a.root, a.packet, a.schedules)
        value = predict(a.packet, a.root, a.pin, p.read(a.schedules), reverse=a.verify)
        result = {"forecasts": revise.record(a.dest, "forecasts", value, a.verify)}
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
