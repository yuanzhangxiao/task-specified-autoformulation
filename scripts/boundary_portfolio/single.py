"""Standalone joint search, pooled selection and proof-only completion."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.discovery_llm import protocol as p
from scripts.graph_completion import study
from scripts.guarded_completion import single as earlier
from scripts.information_revision import upstream
from scripts.joint_admission import history, policy, proof
from scripts.joint_admission import method as baseline
from scripts.model_discovery import fit as original
from scripts.model_discovery import inputs
from scripts.robust_transfer import models

from . import choose, forecast, method


def safety(t, point):
    """Carry the sign certificate for the actual primary only."""
    if point and point.get("source") == "terminal":
        from . import derive

        derive.restore(t, point)
        return point["boundary"]
    return proof.inspect(t, point)


def equations(t, point):
    if point and point.get("source") == "terminal":
        from . import derive

        f, p = derive.restore(t, point)
        n = len(f.model.flows) - 1
        raw = point["model"]
        base = {
            "model": raw | {"flows": raw["flows"][:-1]},
            "addition": None,
            "result": {"theta": [*p[:n], *p[n + 1 :]]},
        }
        lines = models.equations(t.brief, base)
        role = point["boundary"]["target"]
        idx = t.brief.y.index(role)
        if not lines[idx].startswith(f"d{role}/"):
            raise ValueError("Mismatched equation order")
        lines[idx] += f" + ({p[n]:.17g})"
        return lines
    return models.equations(t.brief, point)


def fit(packet: Path, request: Path, root: Path, *, verify=False, **settings):
    if request.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use a separate work folder")
    original.workspace(packet, root, verify, "lock.json")
    problem = inputs.load(packet, request)
    with _lock(root):
        code = method.version()
        inherited = baseline.version()
        checked = verify or (root / "lock.json").exists()
        plan = p.save(
            root / "plan.json",
            {"method": code, "packet": packet.name, "inputs": problem.identity},
            verify=checked,
        )
        initial = root / "previous"
        prev = earlier.fit(packet, request, initial, verify=checked, **settings)
        if prev["status"] == "awaiting_responses":
            return prev
        before, _, parent, completion, folder = history.standalone(
            initial,
            prev["pin"],
            packet,
            problem.identity,
            inherited["inherited"],
            inherited["completion"],
        )
        choices, result = policy.compare(
            problem,
            folder,
            completion,
            inherited["completion"],
            parent,
            before,
            root / "training",
            root / "attempts",
            p.digest(inherited),
            verify=checked,
        )
        full, decision = choose.apply(problem, choices, result)
        choice = full[choose.PRIMARY]
        exported = study.save_model(root, choose.PRIMARY, choice, checked)
        if (
            method.version() != code
            or inputs.fingerprint(packet, request) != problem.identity
        ):
            raise ValueError("Method or public packet changed")
        entry = {
            "plan": plan,
            "source": prev["pin"],
            "summary": result,
            "portfolio": decision,
            "models": {choose.PRIMARY: exported},
        }
        pin = p.save(root / "lock.json", entry, verify=checked)
        point = choice["selected"]
        return {
            "status": "complete",
            "pin": pin,
            "model": exported,
            "guard": result["action"],
            "pooled": decision["pool"],
            "remedy": decision["terminal"]["status"],
            "change": prev["change"],
            "additional_work": result["work"],
            "original_completion_work": prev["original_completion_work"],
            "previous_guard": prev["guard"],
            "previous_guard_work": prev["additional_work"],
            "replaced": choice != before,
            "primary_sign": safety(problem.data, point),
            "formally_supported": choice["supported"],
            "physical_identity": "unestablished",
            "partial_reading": prev["partial_reading"],
            "equations": equations(problem.data, point),
            "training_nmse": point["result"]["loss"] if point else None,
        }


def predict(packet, request, root, pin, question, *, reverse=False):
    if not pin:
        raise ValueError("Require the training pin")
    record = p.load(root / "lock.json", pin)
    plan = p.load(root / "plan.json", record["plan"])
    problem = inputs.load(packet, request)
    if (
        plan["inputs"] != problem.identity
        or packet.name != plan["packet"]
        or method.version() != plan["method"]
    ):
        raise ValueError("Different problem or code identity")
    chosen = upstream.model(root, record, choose.PRIMARY)
    answers, attempts = forecast.batch(
        problem.data, packet.name, chosen, question, reverse=reverse
    )
    sign = safety(problem.data, chosen["selected"])
    certified = {
        k: bool(
            sign["verified"]
            and not v["forecast"]["curve"]["fallback"]
            and v["forecast"]["served"] == chosen["primary"]
        )
        for k, v in answers.items()
    }
    return {
        "fit": pin,
        "question": p.digest(question),
        "responses": answers,
        "failures": attempts,
        "primary_sign": sign,
        "delivered_by_certified_primary": certified,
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
