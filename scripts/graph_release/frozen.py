"""Research freeze 3. Public training packet to reviewed equations or abstention.

Use this entry point for new work. All inherited choices remain in their
original directories. A basis recovery is explicitly labeled. Only the
outer assessment is used to report confirmatory scientific evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts import orion_training

from . import (
    adjudicate,
    aliases,
    bounded,
    closure,
    construct,
    guard,
    language,
    locks,
    pipeline,
    release,
)
from .topology import Fact

VERSION = "graph-research-freeze-3"


def implementation():
    """This identity also pins the base engine, graph tests and guard."""
    return {
        "version": VERSION,
        "entry": locks.revision("frozen"),
        "adjudication": adjudicate.implementation(),
        "recovery": bounded.implementation(),
    }


def _assessment(root, base, prompt, rows, c, method):
    if c is None:
        return {"status": "no_supported_probabilistic_contract"}
    if c["independent_gaussian_sd"]:
        status = base["inference"]["status"]
        if status == "conditional_point_mixture":
            return adjudicate.from_fit(root / "base", prompt, rows, method)
        return {"status": "unresolved", "reason": status}
    if c["error_bounds"]:
        evidence = construct.compile_evidence(c, rows).report
        return {"status": "bounded", "evidence": evidence}
    return {"status": "descriptive_only"}


def _model_check(item, audit):
    """Check every candidate against the same simultaneous restrictions."""
    graph = audit["closure"]
    constraints = closure.Constraints(
        tuple(Fact(*x) for x in graph["atoms"]),
        tuple(graph["allowed"]),
        graph["evaluated"],
        graph["certified_intervals"],
        graph["unresolved"],
    )
    witnesses = []
    choice = item["choice"]
    for i, m in enumerate([choice["model"], *choice["alternatives"]]):
        support, _ = guard._paths(choice["engine"], m)
        clause = constraints.obstruction(support)
        if clause is not None:
            witnesses.append({"alternative": i, "unmet": sorted(clause)})
    return witnesses


def _review_audit(audit, payload):
    status = audit["status"]
    if status == "unresolved":
        return "resolve_measurement_or_assessment", []
    if status == "bounded" and "impossible" in audit["evidence"]:
        return "clarify_specification_or_error_bound", []
    if status != "assessed":
        return None, []
    action = audit["review"]["action"]
    if action in {"review_observations_or_assumptions", "review_prohibition"}:
        return action, []
    if payload["route"] != "abstain":
        bad = _model_check(payload, audit)
        if bad:
            return "revise_missing_transmissions", bad
    return None, []


def _verdict(c, base, payload, recovery, checked, audit, groups):
    refuse, witnesses = _review_audit(audit, payload)
    if refuse:
        return "abstain", refuse, witnesses
    if payload["route"] == "abstain":
        if base["action"] == "clarify_unread_instruction":
            return "abstain", base["action"], []
        if c is not None and c["independent_gaussian_sd"]:
            # Only the designated assessment can justify a scientific challenge.
            return "abstain", "unresolved_training_or_fit_gate", []
        return "abstain", base["action"], []
    if checked["verdict"] != "pass":
        return "abstain", "review_forecast_guard", []
    if recovery:
        return "warning", "minimax_recovery", []
    if groups:
        return "warning", "inseparable_supplied_signals", []
    if audit.get("closure", {}).get("unresolved") or audit.get("local", {}).get(
        "unverified"
    ):
        return "warning", "incomplete_statistical_screen", []
    return payload["route"], base["action"], []


def fit(root: Path, prompt: str, rows: list[dict], *, rule: str = "gaussian") -> dict:
    """Register the procedure before fitting. No post-start forecast input here."""
    if rule not in adjudicate.RULES:
        raise ValueError("Choose one fixed evidence procedure")
    train = orion_training.public_rows(prompt, rows)
    public = content_hash([prompt, train])
    code = implementation()
    with _lock(root):
        plan = locks.pin(root, {"public": public, "rule": rule}, code)
        base = pipeline.fit(root / "base", prompt, train)
        c = None
        if (
            language.portable(prompt)
            and base["choice"].get("stage") != "interpretation"
        ):
            c = language.interpret(prompt, train)
        if rule == "paired" and (not c or not c["independent_gaussian_sd"]):
            raise ValueError("Provide target scales for the paired assessment")
        groups = aliases.interchangeable([inputs(r) for r in train]) if c else ()
        assessment = locks.stage(
            root,
            "assessment",
            plan,
            lambda: _assessment(root, base, prompt, train, c, rule),
        )
        recovery = bool(c and bounded.permitted(base, c))
        payload = (
            bounded.fit(root / "bounded", base, prompt, train) if recovery else base
        )
        if payload["route"] == "abstain":
            review = {
                "verdict": "abstain",
                "export": payload["artifact_sha256"],
                "reasons": ["upstream_refusal"],
                "alternatives": [],
            }
        else:
            reviewer = bounded.review if recovery else guard.review
            review = locks.stage(
                root,
                "review",
                content_hash([plan, payload["artifact_sha256"]]),
                lambda: reviewer(payload, prompt, train),
            )
        if (
            payload["public"] != public
            or review["export"] != payload["artifact_sha256"]
            or code != implementation()
            or public != content_hash([prompt, train])
        ):
            raise ValueError("Changed guard, public packet or workflow")
        route, action, missing = _verdict(
            c, base, payload, recovery, review, assessment, groups
        )
        engine = "bounded" if recovery else base["engine"]
        why = (
            payload["reason"]
            if route != "abstain"
            else ", ".join(review["reasons"])
            if action == "review_forecast_guard"
            else action.replace("_", " ")
        )
        return sealed_write(
            root / "export.json",
            locks.plain(
                {
                    "protocol": VERSION,
                    "semantics": content_hash(code),
                    "plan": plan,
                    "public": public,
                    "training_only": True,
                    "engine": engine,
                    "route": route,
                    "reason": why,
                    "action": action,
                    "review": review,
                    "mode": "portable" if language.portable(prompt) else "legacy",
                    "base": {
                        "digest": base["artifact_sha256"],
                        "route": base["route"],
                        "engine": base["engine"],
                        "expanded": base["expanded"],
                    },
                    "evidence": assessment,
                    "unmet": missing,
                    "aliases": groups,
                    "payload": payload if route != "abstain" else None,
                    "scope": (
                        "Only evidence is confirmatory under its stated assumptions. "
                        "Payload training diagnostics are exploratory."
                    ),
                }
            ),
        )


def fit_packet(root: Path, folder: Path, *, rule: str = "gaussian") -> dict:
    return fit(root, *release.packet(folder), rule=rule)


def predict(export: dict, events: list[dict], *, alternative: int = 0) -> list[dict]:
    """Keep training evidence, model receipt and tested alternatives inseparable."""
    if (
        not release._verified(export)
        or export.get("protocol") != VERSION
        or export.get("training_only") is not True
        or export.get("route") not in {"original", "warning"}
        or export.get("semantics") != content_hash(implementation())
        or export.get("review", {}).get("verdict") != "pass"
        or not export.get("payload")
    ):
        raise ValueError(
            "A verified issued model under the frozen workflow is required"
        )
    item = export["payload"]
    reviewed = export["review"]
    if (
        item["public"] != export["public"]
        or reviewed["export"] != item["artifact_sha256"]
        or type(alternative) is not int
        or not 0 <= alternative < len(reviewed["alternatives"])
        or reviewed["alternatives"][alternative]["verdict"] != "pass"
        or reviewed["alternatives"][alternative]["alternative"] != alternative
    ):
        raise ValueError("Unreviewed export or alternative")
    if export["engine"] == "bounded":
        if item.get("base") != export["base"]["digest"]:
            raise ValueError("Recovered fit binding failed")
        return bounded.predict(item, events, alternative=alternative)
    if (
        item["artifact_sha256"] != export["base"]["digest"]
        or item["engine"] != export["engine"]
    ):
        raise ValueError("Upstream identity differs")
    return guard.predict(item, events, alternative=alternative)


def summary(export: dict) -> dict:
    result = {
        k: export[k]
        for k in (
            "artifact_sha256",
            "route",
            "engine",
            "mode",
            "action",
            "reason",
            "aliases",
        )
    }
    a = export["evidence"]
    result["assessment"] = {
        k: a[k] for k in ("status", "reason", "rule", "review", "bayesian") if k in a
    }
    if a["status"] == "bounded":
        result["proof_count"] = len(a["evidence"].get("proofs", []))
        if "impossible" in a["evidence"]:
            result["incompatible"] = a["evidence"]["impossible"]
    if export["payload"] is not None:
        p = export["payload"]
        choice = p if export["engine"] == "bounded" else p["choice"]
        alternatives = [choice["model"], *choice.get("alternatives", [])]
        result["models"] = [m.get("display", []) for m in alternatives]
        result["scope"] = export["review"]["scope"]
    return result


def main(args=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True, dest="command")
    commands.add_parser("identity")
    train = commands.add_parser("fit")
    train.add_argument("--public", type=Path, required=True)
    train.add_argument("--root", type=Path, required=True)
    train.add_argument("--rule", choices=adjudicate.RULES, default="gaussian")
    test = commands.add_parser("predict")
    test.add_argument("--export", type=Path, required=True)
    test.add_argument("--events", type=Path, required=True)
    test.add_argument("--alternative", type=int, default=0)
    test.add_argument("--out", type=Path)
    args = cli.parse_args(args)
    if args.command == "identity":
        result = {"protocol": VERSION, "semantics": content_hash(implementation())}
    elif args.command == "fit":
        result = summary(fit_packet(args.root, args.public, rule=args.rule))
    else:
        export = sealed_read(args.export)
        events = release.read_json(args.events)
        value = predict(export, events, alternative=args.alternative)
        result = {
            "export": export["artifact_sha256"],
            "alternative": args.alternative,
            "events": content_hash(events),
            "predictions": value,
        }
        if args.out:
            saved = sealed_write(args.out, result)
            result = {"artifact_sha256": saved["artifact_sha256"], "events": len(value)}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
