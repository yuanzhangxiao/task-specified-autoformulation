"""One protected construction and revision path from public training observations."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.verification_feedback import revise

from . import fit, inputs, protect

MAIN = "revision"


def citations(problem: inputs.Problem) -> dict:
    """Keep the distinction between a predicate and the language still outside it."""
    return {
        v.citation: list(v.remaining)
        for v in problem.context.program.lines
        if v.remaining
    }


def branch(
    problem: inputs.Problem,
    first: dict,
    directory: Path,
    parent: str,
    method: str,
    verify: bool,
) -> dict:
    """Each policy can see the initial pool and its own descendants only."""
    step = revise.disposition(first)
    history = {}
    selected = first["refined"]
    guard = None
    pin = parent
    if step == "construct" and method != "keep":
        if not verify:
            directory.mkdir(exist_ok=True)
        history, pin = revise.construct(
            problem.data, problem.context, first, directory, parent, method, verify
        )
        selected, guard = protect.choose(first, history)
    final = revise.decision(first, selected, history)
    key = final["forecast"]
    row = final["selected"][key]
    status = row["assessment"]["grade"]
    if row["endorsed"] != final["forecast_supported"] or row["endorsed"] != bool(
        status == "supported" and first["covered"]
    ):
        raise ValueError("Inconsistent scientific endorsement")
    return {
        "last": pin,
        "method": method,
        "action": "stop_before_revision" if method == "keep" else step,
        "decision": selected["complete"]["decision"],
        "switch_guard": guard,
        "contrast_changes": protect.event_changes(
            final["before"]["checks"], row["assessment"]["checks"]
        ),
        "parent": first["selection"],
        "mathematical_grade": status,
        "numerical_calls": sum(v["diagnostic"]["calls"] for v in history.values()),
        "source_slots": first["aliases"].get(key, [key]),
        "changed": row["fit"]["option"] != first["fits"][first["selection"]]["option"],
        **final,
    }


def decide(
    problem: inputs.Problem,
    pool: dict,
    dest: Path,
    pin: str,
    controls: bool,
    order: str,
    verify: bool,
) -> dict:
    """Never revise solely to fill an interpretation gap or a missing measurement."""
    if not pool["trials"]:
        return {"status": "no_eligible_fit", "strategies": {}, "primary": None}
    first = revise.enrollment(problem.data, problem.context, pool["trials"])
    basis = revise.record(
        dest,
        "assessment",
        {"plan": pin, "pool": pool[ids.DIGEST], "initial": first},
        verify,
    )
    policies = {"initial": "keep", MAIN: order}
    if controls:
        policies["refit"] = "refit"
    strategies = {
        k: branch(problem, first, dest / k, basis, method, verify)
        for k, method in policies.items()
    }
    return {"status": "selected", "strategies": strategies, "primary": MAIN}


def sources() -> dict:
    return fit.sources() | {
        "decision": ids.sha(Path(__file__)),
        "protection": ids.sha(Path(protect.__file__)),
    }


def run(
    packet: Path,
    request: Path,
    dest: Path,
    *,
    controls: bool = False,
    order: str = "static",
    verify: bool = False,
) -> dict:
    """Public entry point. The primary never depends on a control's outcome."""
    if order not in set(revise.POLICIES) - {"refit"}:
        raise ValueError("Unknown revision order")
    fit.workspace(packet, dest, verify, "result.json")
    problem = inputs.load(packet, request)
    method = sources()
    config = problem.identity | {"order": order, "controls": controls, "version": 1}
    with _lock(dest):
        pin = locks.pin(dest, config, method)
        pool = fit.start(problem, packet, request, dest / "initial", verify=verify)
        selected = decide(problem, pool, dest, pin, controls, order, verify)
        if (
            method != sources()
            or inputs.fingerprint(packet, request) != problem.identity
        ):
            raise ValueError("Training evidence or method changed")
        result = {
            "plan": pin,
            "inputs": problem.identity,
            "packet": packet.name,
            "keys": problem.data.brief.keys,
            "settings": problem.data.data.info,
            "pool": pool[ids.DIGEST],
            "charged": pool["charged"],
            "eligible": pool["eligible"],
            "sketch_requests": len(problem.records),
            "numerical_calls": sum(row["calls"] for row in pool["costs"].values()),
            "covered": problem.context.program.covered,
            "residuals": citations(problem),
            "physical_identity": "unestablished",
            **selected,
        }
        tag = revise.record(dest, "result", result, verify)
        return ids.read(dest / "result.json", tag)


def summary(result: dict) -> dict:
    """Separate numerical, mathematical and physical evidence."""
    out = {
        k: result[k]
        for k in (
            "status",
            "charged",
            "eligible",
            "covered",
            "physical_identity",
            ids.DIGEST,
        )
    }
    if result["primary"]:
        main = result["strategies"][result["primary"]]
        item = main["selected"][main["forecast"]]
        out.update(
            initial=main["before"]["grade"],
            final=main["mathematical_grade"],
            training_nmse=item["fit"]["result"]["loss"],
            revision=main["action"],
            extra_starts=main["charged"],
            forecast=main["forecast"],
            full_formal_support=main["forecast_supported"],
            open_clauses=sorted(result["residuals"]),
        )
    return out
