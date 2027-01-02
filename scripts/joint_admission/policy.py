"""Use the same training-only group nominations and hard checks in all arms."""

from __future__ import annotations

from dataclasses import asdict
from math import fsum, isfinite
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths.integrate import inputs
from scripts.function_revision import optimize, screen
from scripts.graph_completion import blocks, offers, review, search, selector, trace
from scripts.graph_release import locks
from scripts.information_revision.intervals import Intervals
from scripts.model_discovery.inputs import Problem
from scripts.robust_transfer import backup, menu

from . import edits, fit, local, proof

PRIOR = "guarded"
PRIMARY = "joint"
ARMS = (PRIOR, edits.FIXED, *fit.LOSSES)


def eligible(folds: list[dict]):
    """The original event-weighted rule, extended to the common menu."""
    if len(folds) != 3 or not all(f["comparable"] for f in folds):
        return {}, {"reason": "insufficient_groups"}
    keys = [
        offers.CONTROL,
        *(local.label(a, k) for a in fit.LOSSES for k in edits.LIMITS),
    ]
    summary = {}
    for f in folds:
        if set(f["scores"]) != set(keys):
            raise ValueError("Mismatched families")
    for key in keys:
        scores = [f["scores"][key] for f in folds]
        errors = [q["loss"] for row in scores for q in row["events"]]
        if not errors or not all(isfinite(v) and v >= 0 for v in errors):
            raise ValueError("Invalid group losses")
        summary[key] = {
            "score": fsum(errors) / len(errors),
            "means": [row["mean"] for row in scores],
            "failures": sum(row["failed"] for row in scores),
        }
    base = summary[offers.CONTROL]
    winners = {}
    for name, v in summary.items():
        v["wins"] = sum(
            b - a > 1e-12 for a, b in zip(v["means"], base["means"], strict=True)
        )
        if (
            name != offers.CONTROL
            and not v["failures"]
            and v["wins"] >= 2
            and base["score"] - v["score"] > screen.margin(base["score"])
        ):
            winners[name] = v["score"]
    return winners, summary


def choose(problem: Problem, options: dict, scores: dict):
    """Within a family pick on training. Across families use blocked error."""
    answer = {PRIOR: None}
    for arm in ARMS[1:]:
        loss = PRIMARY if arm == edits.FIXED else arm
        allowed = (edits.FIXED,) if arm == edits.FIXED else edits.LIMITS
        choices = {k: local.label(loss, k) for k in allowed}
        cv = {k: scores[key] for k, key in choices.items() if key in scores}
        points = [options[choices[k]] for k in cv if options[choices[k]] is not None]
        answer[arm] = search.pick(problem, points, criterion=cv)
    return answer


def gate(problem: Problem, record: dict, parent: dict, incumbent: dict):
    """Abstain outside measured sign obligations and the clean prior route."""
    for service in (parent, incumbent):
        backup.verify(service)
        if service["supported"] != menu.supported(problem, service["selected"]):
            raise ValueError("Different binding support")
    t = problem.data
    status, d = trace.eligibility(Intervals(t), parent["selected"])
    if (
        record["incumbent"] != p.digest(parent)
        or record["action"] != status
        or record["diagnosis"] != (d and locks.plain(d.record()))
    ):
        raise ValueError("Changed entry or diagnosis")
    check = proof.inspect(t, incumbent["selected"])
    b = t.brief
    if status != "complete":
        if parent != incumbent:
            raise ValueError("Unrecorded change")
        return status, check
    if "nonnegative" not in {b.task.domains[b.keys[k]] for k in b.y}:
        return "no_measured_obligation", check
    if check["verified"]:
        return "already_verified", check
    if check["reason"] not in {"boundary_open", "growth_open"}:
        return check["reason"], check
    if len(b.y) > 2 or len(b.y) + len(Intervals(t).roles) > 5:
        return "outside_dimension_budget", check
    if len(record["folds"]) != 3 or not all(
        row.get("comparable") and row.get("result")
        for row in [*record["folds"], record["full"]]
    ):
        return "insufficient_comparable_groups", check
    return "invite", check


def _fold(
    problem, split, meta, structure, previous, source, folder, store, method, verify
):
    part = blocks.complement(problem, split)
    choices, record = local.train(
        part,
        previous,
        meta["result"],
        source,
        structure,
        folder,
        store,
        method,
        verify=verify,
    )
    requests = [inputs(problem.data.rows[i]) for i in split.omit]
    predictions = selector.predictions(part.data, choices, requests)
    seal = p.save(
        folder / "omitted.json",
        {"result": record["result"], "requests": requests, "forecasts": predictions},
        verify=verify,
    )
    scores = selector.measure(part.data, split.omit, problem.data.rows, predictions)
    if scores[offers.CONTROL] != meta["scores"][offers.CONTROL]:
        raise ValueError("Different restarted anchor")
    return record | {"forecasts": seal, "scores": scores}


def compare(
    problem: Problem,
    previous: Path,
    record: dict,
    source: str,
    parent: dict,
    incumbent: dict,
    where: Path,
    store: Path,
    method: str,
    *,
    verify=False,
):
    """All sealed local work is reused only under an identical design and method."""
    action, check = gate(problem, record, parent, incumbent)
    info = {
        "method": method,
        "incumbent": p.digest(incumbent),
        "parent": p.digest(parent),
        "certificate": check,
        "action": action,
        "work": search.totals([]),
        "winners": dict.fromkeys(ARMS),
    }
    if action != "invite":
        return dict.fromkeys(ARMS, incumbent), locks.plain(info)
    reg = p.load(previous / "splits.json", record["registration"])
    splits = blocks.assignment(problem.data)
    if (
        len(splits) != 3
        or reg["method"] != source
        or reg["splits"] != locks.plain([asdict(z) for z in splits])
        or any(
            reg["entry"][k] != record[k] for k in ("action", "diagnosis", "incumbent")
        )
    ):
        raise ValueError("Different training groups or receipt")
    old = parent["selected"]
    current = incumbent["selected"]
    g = old["model"]
    folds = []
    for i, (split, meta) in enumerate(zip(splits, record["folds"], strict=True)):
        label = f"fold-{i}"
        folds.append(
            _fold(
                problem,
                split,
                meta,
                g,
                previous / label,
                source,
                where / label,
                store,
                method,
                verify,
            )
        )
    scores, summary = eligible(folds)
    options, full = local.train(
        problem,
        previous / "full",
        record["full"]["result"],
        source,
        g,
        where / "full",
        store,
        method,
        old=old,
        comparison=current,
        verify=verify,
    )
    final = choose(problem, options, scores)
    services = {k: review.package(problem, incumbent, q) for k, q in final.items()}
    for k, q in final.items():
        if q:
            if (
                not q["boundary"]["verified"]
                or not backup.protects(current, q)
                or (incumbent["supported"] and not services[k]["supported"])
            ):
                raise ArithmeticError("Unqualified replacement")
            info["winners"][k] = {"slot": q["slot"], "family": q["source"]}
    cost = search.totals([f["work"] for f in [*folds, full]])
    if (
        cost["slots"] > 4 * sum(edits.LIMITS.values()) * len(fit.LOSSES)
        or cost["calls"] > cost["slots"] * optimize.LIMIT
    ):
        raise ArithmeticError("Overrun")
    info.update(
        folds=folds,
        full=full,
        comparison=summary,
        eligible=scores,
        work=cost,
        action="qualified" if final[PRIMARY] else "declined",
    )
    return services, locks.plain(info)
