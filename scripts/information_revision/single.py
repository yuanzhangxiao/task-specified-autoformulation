"""Standalone public fitting, optional offline function invitation and deployment."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.discovery_llm import protocol as p
from scripts.discovery_llm.dialogue import Dialogue, Waiting
from scripts.model_discovery import fit as inherited
from scripts.model_discovery import inputs
from scripts.robust_transfer import models

from . import catalogue, experiment, method, serve, stages, upstream


def awaiting(wait, stage):
    return {
        "status": "awaiting_responses",
        "stage": stage,
        "plan": str(wait.path),
        "plan_sha256": wait.pin,
    }


def fit(
    packet,
    request,
    root,
    *,
    early="unchanged",
    refine=False,
    verify=False,
    model=None,
    repetition=0,
    initial_reply=None,
    function_reply=None,
):
    """One policy only. Emits a sealed language request without network calls."""
    if (
        early not in catalogue.ARMS
        or request.resolve().is_relative_to(root.resolve())
        or (not model and (initial_reply or function_reply or repetition))
    ):
        raise ValueError("Unregistered fit request")
    inherited.workspace(packet, root, verify, "lock.json")
    problem = inputs.load(packet, request)
    profile = p.profile(model, repetition) if model else None
    code = method.version()
    settings = {
        "packet": packet.name,
        "inputs": problem.identity,
        "method": code,
        "profile": profile,
        "early": early,
        "refine": refine,
    }
    with _lock(root):
        checked = verify or (root / "lock.json").exists()
        if checked and (initial_reply or function_reply):
            raise ValueError("A sealed run accepts no replacement replies")
        plan = p.save(root / "plan.json", settings, verify=checked)
        turn = None
        language = None
        if profile:
            if problem.records:
                raise ValueError("Two sources of initial sketches")
            dialog = Dialogue(root / "initial-language", profile, verify=checked)
            if initial_reply:
                dialog.receive(*initial_reply)
            try:
                records = dialog.ask(problem.data.brief, 0)
            except Waiting as w:
                if function_reply:
                    raise ValueError("No function request before fitting") from w
                return awaiting(w, "initial")
            if dialog.received:
                raise ValueError("Supplied sketch receipt was not used")
            dialog.check()
            problem = replace(problem, records=records)
            language = {"profile": profile, "turns": dialog.log}
            turn = stages.Turn(profile, language, function_reply)
        entry = p.save(
            root / "registration.json",
            {"plan": plan, "language": language},
            verify=checked,
        )
        menu = catalogue.build(problem)
        try:
            seal = experiment.calculate(
                problem,
                root,
                entry,
                menu,
                arms=(early,),
                turn=turn,
                full=False,
                refine=refine,
                verify=checked,
            )
        except Waiting as w:
            if not profile or checked:
                raise ValueError("Missing committed response") from w
            return awaiting(w, "function")
        if (
            inputs.fingerprint(packet, request) != problem.identity
            or method.version() != code
        ):
            raise ValueError("Source changed during fitting")
        data = p.load(root / "case.json", seal)
        policy = upstream.model(root, data, early)
        chosen = policy["selected"]
        pin = p.save(
            root / "lock.json",
            {"plan": plan, "entry": entry, "case": seal},
            verify=checked,
        )
        return {
            "status": "complete",
            "pin": pin,
            "model": data["models"][early],
            "formally_supported": policy["supported"],
            "physical_identity": "unestablished",
            "partial_reading": data["uncovered"],
            "equations": models.equations(problem.data.brief, chosen),
            "training_nmse": chosen["result"]["loss"] if chosen else None,
        }


def predict(packet, request, root, pin, question, *, reverse=False):
    """Forecast from a pinned model with measured starts and schedules only."""
    lock = p.load(root / "lock.json", pin)
    plan = p.load(root / "plan.json", lock["plan"])
    stage = p.load(root / "registration.json", lock["entry"])
    data = p.load(root / "case.json", lock["case"])
    if (
        plan["method"] != method.version()
        or stage["plan"] != lock["plan"]
        or plan["inputs"] != inputs.fingerprint(packet, request)
        or plan["packet"] != packet.name
        or data["registration"] != lock["entry"]
        or data["inputs"] != plan["inputs"]
    ):
        raise ValueError("Changed forecast contract")
    policy = upstream.model(root, data, plan["early"])
    t = inputs.load(packet, request).data
    responses, log = serve.batch(t, packet.name, policy, question, reverse=reverse)
    return {
        "fit": pin,
        "question": p.digest(question),
        "responses": responses,
        "failures": log,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    train = actions.add_parser("fit")
    issue = actions.add_parser("predict")
    for cmd in (train, issue):
        for k in ("packet", "request", "root"):
            cmd.add_argument("--" + k, type=Path, required=True)
    train.add_argument("--early", choices=catalogue.ARMS, default="unchanged")
    train.add_argument("--refine", action="store_true")
    train.add_argument("--verify", action="store_true")
    train.add_argument("--model", choices=tuple(p.MODELS))
    train.add_argument("--repetition", type=int, default=0)
    for name in ("initial", "function"):
        train.add_argument("--" + name + "-reply", nargs=2, metavar=("FILE", "SHA256"))
    issue.add_argument("--pin", required=True)
    issue.add_argument("--schedules", type=Path, required=True)
    issue.add_argument("--dest", type=Path, required=True)
    params = vars(parser.parse_args())
    if params.pop("action") == "fit":
        for k in ("initial_reply", "function_reply"):
            if raw := params[k]:
                params[k] = (Path(raw[0]), raw[1])
        answer = fit(**params)
    else:
        path = params.pop("dest")
        source = params.pop("schedules")
        if (
            path.resolve().is_relative_to(params["packet"].resolve())
            or path.resolve().is_relative_to(params["root"].resolve())
            or path.resolve() in (source.resolve(), params["request"].resolve())
        ):
            raise ValueError("Choose a separate result file")
        requests = p.read(source)
        result = predict(**params, question=requests)
        if result != predict(**params, question=requests, reverse=True):
            raise ValueError("Changed forecast under schedule permutation")
        answer = {"path": str(path), "pin": p.save(path, result)}
    print(p.encode(answer).decode())


if __name__ == "__main__":
    main()
