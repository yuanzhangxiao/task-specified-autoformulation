"""Construct, refine and forecast one public task with the protected policy."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.boundary_portfolio import forecast
from scripts.boundary_portfolio.single import equations, safety
from scripts.discovery_llm import protocol as p
from scripts.graph_completion import study
from scripts.information_revision import upstream
from scripts.model_discovery import fit as original
from scripts.model_discovery import inputs

from . import method, origin, policy


def fit(packet: Path, request: Path, root: Path, *, verify=False, **settings):
    if request.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use separate work folder")
    original.workspace(packet, root, verify, "lock.json")
    problem = inputs.load(packet, request)
    with _lock(root):
        code = method.version()
        check = verify or (root / "lock.json").exists()
        plan = p.save(
            root / "plan.json",
            {
                "method": code,
                "packet": packet.name,
                "inputs": problem.identity,
            },
            verify=check,
        )
        start = origin.from_scratch(
            problem,
            packet,
            request,
            root / "construction",
            check,
            **settings,
        )
        if not isinstance(start, origin.Initial):
            return start
        routes, info = policy.apply(
            problem,
            start.service,
            root / "attempts",
            p.digest(code),
            history=start.history,
            verify=check,
        )
        route = routes[policy.PRIMARY]
        record = study.save_model(root, policy.PRIMARY, route, check)
        origin.require(
            code == method.version()
            and problem.identity == inputs.fingerprint(packet, request)
        )
        seal = p.save(
            root / "lock.json",
            {
                "plan": plan,
                "previous": start.lock,
                "completion": info,
                "models": {policy.PRIMARY: record},
                "inherited_work": start.charges,
            },
            verify=check,
        )
        point = route["selected"]
        return {
            "status": "complete",
            "pin": seal,
            "model": record,
            "continuation": info["status"],
            "selected": info["winners"][policy.PRIMARY],
            "starts": {k: v["work"] for k, v in info["attempts"].items()},
            "prior_nmse": (start.service["selected"] or {})
            .get("result", {})
            .get("loss"),
            "training_nmse": point["result"]["loss"] if point else None,
            "primary_sign": safety(problem.data, point),
            "formally_supported": route["supported"],
            "physical_identity": "unestablished",
            "equations": equations(problem.data, point),
        }


def predict(packet, request, root, pin, question, *, reverse=False):
    if not pin:
        raise ValueError("Need training seal")
    record = p.load(root / "lock.json", pin)
    plan = p.load(root / "plan.json", record["plan"])
    problem = inputs.load(packet, request)
    origin.require(
        plan["method"] == method.version()
        and packet.name == plan["packet"]
        and plan["inputs"] == problem.identity
    )
    route = upstream.model(root, record, policy.PRIMARY)
    answers, log = forecast.batch(
        problem.data, packet.name, route, question, reverse=reverse
    )
    sign = safety(problem.data, route["selected"])
    return {
        "fit": pin,
        "question": p.digest(question),
        "responses": answers,
        "failures": log,
        "primary_sign": sign,
        "delivered_by_certified_primary": {
            k: bool(
                sign["verified"]
                and not v["forecast"]["curve"]["fallback"]
                and v["forecast"]["served"] == route["primary"]
            )
            for k, v in answers.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = parser.add_subparsers(dest="action", required=True)
    train = actions.add_parser("fit")
    issue = actions.add_parser("predict")
    for sub in (train, issue):
        for name in ("root", "request", "packet"):
            sub.add_argument("--" + name, type=Path, required=True)
    train.add_argument("--verify", action="store_true")
    train.add_argument("--model", choices=tuple(p.MODELS))
    train.add_argument("--repetition", type=int, default=0)
    for label in ("initial", "function"):
        train.add_argument("--" + label + "-reply", nargs=2, metavar=("FILE", "SHA256"))
    issue.add_argument("--pin", required=True)
    issue.add_argument("--schedules", type=Path, required=True)
    issue.add_argument("--dest", type=Path, required=True)
    args = vars(parser.parse_args())
    if args.pop("action") == "fit":
        for name in ("initial_reply", "function_reply"):
            if value := args[name]:
                args[name] = (Path(value[0]), value[1])
        answer = fit(**args)
    else:
        path = args.pop("dest")
        source = args.pop("schedules")
        if any(
            path.resolve().is_relative_to(args[k].resolve()) for k in ("packet", "root")
        ) or path.resolve() in {source.resolve(), args["request"].resolve()}:
            raise ValueError("Use a separate output file")
        q = p.read(source)
        result = predict(**args, question=q)
        if result != predict(**args, question=q, reverse=True):
            raise ValueError("Order-sensitive forecast")
        answer = {"path": str(path), "pin": p.save(path, result)}
    print(p.encode(answer).decode())


if __name__ == "__main__":
    main()
