"""One public problem, optional offline language rounds, automatic completion."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.discovery_llm import protocol as p
from scripts.information_revision import serve, upstream
from scripts.information_revision import single as prior
from scripts.model_discovery import fit as original
from scripts.model_discovery import inputs
from scripts.robust_transfer import models

from . import method, selector, study

POLICY = "crossfit"


def fit(
    packet,
    request,
    root,
    *,
    verify=False,
    model=None,
    repetition=0,
    initial_reply=None,
    function_reply=None,
):
    """Apply the predeclared policy without requiring any panel metadata."""
    if request.resolve().is_relative_to(root.resolve()):
        raise ValueError("Keep the request separate")
    original.workspace(packet, root, verify, "lock.json")
    code = method.version()
    problem = inputs.load(packet, request)
    with _lock(root):
        checked = verify or (root / "lock.json").is_file()
        reg = p.save(
            root / "plan.json",
            {
                "method": code,
                "packet": packet.name,
                "inputs": problem.identity,
                "profile": p.profile(model, repetition) if model else None,
            },
            verify=checked,
        )
        checkpoint = root / "parent"
        old = prior.fit(
            packet,
            request,
            checkpoint,
            early="unchanged",
            refine=True,
            verify=checked,
            model=model,
            repetition=repetition,
            initial_reply=initial_reply,
            function_reply=function_reply,
        )
        if old["status"] == "awaiting_responses":
            return old
        parent = p.load(checkpoint / "lock.json", old["pin"])
        base = upstream.model(
            checkpoint, p.load(checkpoint / "case.json", parent["case"]), "unchanged"
        )
        if old["status"] != "complete" or base["primary"] != old["model"]["primary"]:
            raise ValueError("Missing original service")
        policies, summary = selector.compare(
            problem,
            base,
            root / "training",
            root / "attempts",
            p.digest(code),
            verify=checked,
        )
        chosen = policies[POLICY]
        exported = study.save_model(root, POLICY, chosen, checked)
        if (
            inputs.fingerprint(packet, request) != problem.identity
            or method.version() != code
        ):
            raise ValueError("Inputs changed during fitting")
        pin = p.save(
            root / "lock.json",
            {
                "plan": reg,
                "models": {POLICY: exported},
                "source": old["pin"],
                "completion": summary,
            },
            verify=checked,
        )
        point = chosen["selected"]
        return {
            "status": "complete",
            "pin": pin,
            "model": exported,
            "policy": POLICY,
            "trigger": summary["action"],
            "change": summary["winners"][POLICY],
            "extra_work": summary["work"],
            "formally_supported": chosen["supported"],
            "physical_identity": "unestablished",
            "partial_reading": old["partial_reading"],
            "equations": models.equations(problem.data.brief, point),
            "training_nmse": point["result"]["loss"] if point else None,
        }


def predict(packet, request, root, pin, question, *, reverse=False):
    """Read only a sealed service for the same public task."""
    if not pin:
        raise ValueError("Supply the training identity")
    record = p.load(root / "lock.json", pin)
    plan = p.load(root / "plan.json", record["plan"])
    problem = inputs.load(packet, request)
    if (
        plan["packet"] != packet.name
        or plan["inputs"] != problem.identity
        or plan["method"] != method.version()
    ):
        raise ValueError("Changed service contract")
    policy = upstream.model(root, record, POLICY)
    responses, log = serve.batch(
        problem.data, packet.name, policy, question, reverse=reverse
    )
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
