"""Optional training-conditioned proposal in each of the two revision batches."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np

from scripts.feedback_paths import graph
from scripts.flow_verifier import engine
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction import bounds
from scripts.model_discovery import describe, inputs, pipeline, protect
from scripts.verification_feedback import (
    choices,
    decisions,
    invitations,
    library,
    priority,
    revise,
    solver,
)

from . import protocol as p
from .dialogue import Dialogue


def residuals(problem: inputs.Problem, trial: dict) -> dict:
    """Aggregate signed training errors without passing event rows or identities."""
    t = problem.data
    fit, _ = engine.restore(t, trial, problem.context)
    result = {}
    for j, alias in enumerate(t.brief.y):
        key = t.brief.keys[alias]
        errors = []
        for index, row in enumerate(t.rows):
            y = np.asarray(row["targets"][key], dtype=float)
            delta = (fit.predictions[index, j, : len(y)] - y) / t.data.info["sd"][key]
            errors.append(
                [
                    np.mean(delta[1:] ** 2),
                    delta[np.argmax(y)],
                    delta[np.argmin(y)],
                    delta[-1],
                ]
            )
        names = ("nmse", "at_observed_max_sd", "at_observed_min_sd", "final_sd")
        result[alias] = dict(zip(names, np.mean(errors, axis=0).tolist(), strict=True))
        # Means of opposite misses can cancel. Include their dispersion without
        # exposing event identities or observations to the proposal service.
        values = np.asarray(errors)
        result[alias]["worst_event_nmse"] = float(values[:, 0].max())
        result[alias]["rms"] = dict(
            zip(
                names[1:],
                np.sqrt(np.mean(values[:, 1:] ** 2, axis=0)).tolist(),
                strict=True,
            )
        )
    if not np.isclose(
        np.mean([v["nmse"] for v in result.values()]),
        trial["result"]["loss"],
        rtol=1e-8,
        atol=1e-11,
    ):
        raise ValueError("Inconsistent training feedback")
    return result


def evidence(
    problem: inputs.Problem,
    assessment: dict,
    trial: dict,
    history: dict,
    previous_offer: dict | None,
) -> dict:
    """Expose only fitted equations, training summaries and typed binding checks."""
    checks = [
        {k: c.get(k) for k in (*decisions.LABELS, "status", "basis")}
        | {"action": decisions.route(c)}
        for c in assessment["checks"]
    ]
    return {
        "equations": describe.equations(problem.data.brief, trial),
        "training_nmse": assessment["loss"],
        "mean_predicted_minus_observed": residuals(problem, trial),
        "binding_checks": checks,
        "previous_offer": previous_offer,
        "previous_batch": [
            {
                "source": v["option"]["source"],
                "family": v["option"]["family"],
                "start": v["option"]["start"],
                "eligible": v["assessment"] is not None,
                "protected": bool(v["change"] and v["change"]["protected"]),
                "nmse": v["assessment"]["loss"] if v["assessment"] else None,
                "statuses": [c["status"] for c in v["assessment"]["checks"]]
                if v["assessment"]
                else [],
            }
            for _, v in sorted(history.items())
        ],
    }


def offer(task: library.Task, rec: dict, used: set[str]) -> tuple[dict | None, str]:
    """Preserve a deterministic pair unless a new legal hypothesis can replace it."""
    if rec["status"] != "parsed":
        return None, rec["status"]
    try:
        candidate = graph.from_sketch(task.t.brief, rec["answer"])
    except ValueError:
        return None, "rejected"
    if candidate.key in used:
        return None, "duplicate"
    if bounds.screen(candidate, task.obs)["excluded"]:
        return None, "incompatible_order"
    option = library.option(candidate, "revision_sketch", "hosted_revision")
    return locks.plain(
        option | {"key": candidate.key, "cost": candidate.cost}
    ), "invited"


def intervention(
    problem: inputs.Problem,
    dialog: Dialogue,
    first: dict,
    history: dict,
    prior: str,
    regular: dict,
    blocked: set[str],
    task: library.Task,
    turn: int,
    previous_offer: dict | None,
) -> dict:
    """A protected first-wave winner may become the second editable parent."""
    selection = protect.choose(first, history)[0] if history else first["refined"]
    key = selection["complete"]["primary"]["key"]
    row, trial = choices.extract(first, history, key)
    if "model" not in trial["option"] or not decisions.requests(row["checks"]):
        return {"status": "no_actionable_graph"}
    if key != first["selection"] and key not in history:
        # A switch to a different old graph would have no certified ancestry.
        return {"status": "other_initial_candidate"}
    (record,) = dialog.ask(
        problem.data.brief,
        turn,
        previous=prior,
        evidence=evidence(problem, row, trial, history, previous_offer),
    )
    option, status = offer(task, record, blocked)
    check = {"status": status, "question": dialog.log[-1], "parent": key}
    # A second call sees what actually happened to the first proposal, even
    # if it was a duplicate. Never feed raw model text back into a prompt.
    check["feedback"] = {"status": status}
    if status in {"invited", "duplicate", "incompatible_order"}:
        checked = graph.from_sketch(problem.data.brief, record["answer"])
        check["feedback"]["structure"] = asdict(checked)
    if option:
        origin = key if key in history else "root"
        last = turn * priority.WIDTH - 1
        displaced = []
        invitations.checked(problem.data, option)
        for j in range(2):
            name = f"new-{last:02d}-{j}"
            displaced.append(regular[name]["key"])
            regular[name] = {
                k: option[k] for k in ("key", "model", "source", "family", "cost")
            } | {"start": j, "initial": None, "parent": origin}
        if len(set(displaced)) != 1:
            raise ValueError("Expected a complete displaced pair")
        check.update(
            graph=option["key"],
            displaced=displaced[0],
            slots=[f"new-{last:02d}-{j}" for j in range(2)],
        )
        blocked.add(option["key"])
    return check


def revision(
    problem: inputs.Problem,
    first: dict,
    folder: Path,
    basis: str,
    dialog: Dialogue,
    verify: bool,
    initial: dict,
) -> dict:
    """Allocate at most one replacement pair per wave, retaining all fit guards."""
    t, ctx = problem.data, problem.context
    parent = first["selection"]
    trial = first["fits"][parent]
    task = library.Task.make(t, ctx.program)
    menu = library.options(task, trial)
    seeds = invitations.continuation(t, trial)
    ordinary = priority.choose(menu, set(), priority.WAVES * priority.WIDTH)
    waves = []
    for i in range(priority.WAVES):
        start = i * priority.WIDTH
        picks = [("root", x) for x in ordinary[start : start + priority.WIDTH]]
        waves.append(invitations.slots(t, picks, start, seeds))
    blocked = {opt["key"] for group in waves for opt in group.values()}
    blocked.update(
        graph.restore(t.brief, x["model"]).key for x in initial.values() if "model" in x
    )
    previous = revise.record(
        folder, "menu", {"plan": basis, "menu": menu, "ordinary": waves}, verify
    )
    history = {}
    previous_offer = None
    offers = []
    for i, group in enumerate(waves):
        report = intervention(
            problem,
            dialog,
            first,
            history,
            previous,
            group,
            blocked,
            task,
            i + 1,
            previous_offer,
        )
        previous_offer = report.get("feedback")
        offers.append(
            {"batch": i + 1, "requested": "question" in report}
            | {k: v for k, v in report.items() if k not in {"feedback", "question"}}
        )
        plan = revise.record(
            folder,
            f"round-{i}-plan",
            {"previous": previous, "slots": group, "offer": report},
            verify,
        )
        records = {
            k: solver.run(
                t,
                ctx,
                basis,
                folder / "cache",
                v,
                first["rows"][parent],
                history,
                verify,
            )
            for k, v in sorted(group.items(), reverse=verify)
        }
        if records.keys() & history.keys() or len(records) != 2 * priority.WIDTH:
            raise ValueError("Changed revision budget")
        previous = revise.record(
            folder, f"round-{i}", {"plan": plan, "records": records}, verify
        )
        history.update(records)
    picked, guard = protect.choose(first, history)
    final = revise.decision(first, picked, history)
    key = final["forecast"]
    row = final["selected"][key]
    if row["endorsed"] != final["forecast_supported"] or row["endorsed"] != bool(
        row["assessment"]["grade"] == "supported" and first["covered"]
    ):
        raise ValueError("Inconsistent scientific endorsement")
    return {
        "last": previous,
        "revision_invitations": offers,
        "method": "llm_feedback",
        "action": "construct",
        "decision": picked["complete"]["decision"],
        "switch_guard": guard,
        "contrast_changes": protect.event_changes(
            final["before"]["checks"], row["assessment"]["checks"]
        ),
        "parent": parent,
        "mathematical_grade": row["assessment"]["grade"],
        "numerical_calls": sum(r["diagnostic"]["calls"] for r in history.values()),
        "source_slots": first["aliases"].get(key, [key]),
        "changed": row["fit"]["option"] != trial["option"],
        **final,
    }


def decide(
    problem: inputs.Problem,
    pool: dict,
    root: Path,
    pin: str,
    dialog: Dialogue,
    verify: bool,
) -> dict:
    """Leave abstentions, proof gaps and already successful parents untouched."""
    if not pool["trials"]:
        return pipeline.decide(problem, pool, root, pin, False, "static", verify)
    first = revise.enrollment(problem.data, problem.context, pool["trials"])
    basis = revise.record(
        root,
        "assessment",
        {"plan": pin, "pool": pool[p.SEAL], "initial": first},
        verify,
    )
    initial = pipeline.branch(problem, first, root / "initial", basis, "keep", verify)
    folder = root / pipeline.MAIN
    if revise.disposition(first) == "construct":
        nominations = ids.read(
            root / "initial" / "nominations.json", pool["nominations"]
        )
        main = revision(
            problem, first, folder, basis, dialog, verify, nominations["slots"]
        )
    else:
        main = pipeline.branch(problem, first, folder, basis, "static", verify)
        main["method"] = "llm_feedback"
    return {
        "status": "selected",
        "primary": pipeline.MAIN,
        "strategies": {"initial": initial, pipeline.MAIN: main},
    }
