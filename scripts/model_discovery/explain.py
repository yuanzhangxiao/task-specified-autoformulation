"""Separate executable findings, proposed interpretations and evidence still needed."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import graph
from scripts.flow_verifier import domains, engine
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.graph_release.release import read_json
from scripts.verification_feedback import revise

from . import (
    channels,
    comparisons,
    describe,
    forecast,
    inputs,
    interaction,
    mechanism,
    scale,
    transmission,
    witnesses,
)


def hypotheses(problem: inputs.Problem, trial: dict) -> list[dict]:
    """Never identify coordinates by a renaming-invariant graph hash alone."""
    offers = []
    for rec in problem.records:
        if rec["status"] != "parsed":
            continue
        ans = rec["answer"]
        try:
            m = graph.from_sketch(problem.data.brief, ans)
        except ValueError:
            continue
        if trial["option"] != {"model": locks.plain(asdict(m))}:
            continue
        offers.append(
            {
                "source": "unverified_sketch",
                "request": rec["request"],
                "hypothesis": ans["hypothesis"],
                "roles": {
                    n: v["role"] for n, v in zip(m.z, ans["hidden"], strict=True)
                },
            }
        )
    return offers


def entry(problem: inputs.Problem, row: dict) -> dict:
    """A verdict about a mathematical reading never identifies a physical mediator."""
    t = problem.data
    trial = row["fit"]
    checked, _ = engine.restore(t, trial, problem.context)
    findings = []
    for line in row["assessment"]["checks"] + row["assessment"]["optional"]:
        bindings = witnesses.collect(checked.r, line, checked)
        findings.append(
            {
                "claim": line,
                "participants": sorted({v["actor"] for v in bindings}),
                "witnesses": bindings,
                "conditional_process": mechanism.mechanism(
                    checked.r, line, trial["result"]["theta"], bindings=bindings
                ),
            }
        )
    return {
        "fit": trial,
        "equations": describe.equations(t.brief, trial),
        "training_nmse": trial["result"]["loss"],
        "mathematical_grade": row["assessment"]["grade"],
        "formal_support": row["endorsed"],
        "findings": findings,
        "interpretation_proposals": hypotheses(problem, trial),
        "identity": "unestablished",
        "domain": domains.certified(checked.r),
        "scale": scale.audit(t, trial),
        "transmission": transmission.assess(t, trial, checked),
    }


def chosen(result: dict) -> dict:
    """An alternative explains another reading only if its own evidence permits it."""
    choices = {}
    for k, v in result["strategies"].items():
        keys = {"forecast": v["forecast"]}
        if v["supported_alternative"] and v["supported_alternative"] != v["forecast"]:
            keys["alternative"] = v["supported_alternative"]
        choices[k] = {role: v["selected"][name] for role, name in keys.items()}
    return choices


def explain(problem: inputs.Problem, result: dict) -> dict:
    if result["inputs"] != problem.identity:
        raise ValueError("Different public reading")
    outcomes = {}
    mapping = {}
    for strategy, models in chosen(result).items():
        mapping[strategy] = {}
        for role, row in models.items():
            code = ids.content_hash(row)
            if code not in outcomes:
                outcomes[code] = entry(problem, row)
            mapping[strategy][role] = code
    info = result["settings"]
    return {
        "mapping": mapping,
        "models": outcomes,
        "primary": result["primary"],
        "aliases": {
            k: {"channel": v, "divisor": info["scale"][v]}
            for k, v in result["keys"].items()
        },
        "time_divisor": info["duration"],
        "open_clauses": result["residuals"],
        "status": result["status"],
    }


def source() -> dict:
    return {
        Path(p).name: ids.sha(Path(p))
        for p in (
            __file__,
            describe.__file__,
            mechanism.__file__,
            channels.__file__,
            comparisons.__file__,
            transmission.__file__,
            witnesses.__file__,
            interaction.__file__,
            scale.__file__,
            forecast.__file__,
        )
    }


def run(
    packet: Path, request: Path, root: Path, pin: str, *, verify: bool = False
) -> str:
    """Associate one frozen discovery result with a separate interpretation artifact."""
    if root.is_symlink():
        raise ValueError("Use the original model folder")
    _, result = forecast.model(packet, root, pin)
    problem = inputs.load(packet, request)
    analysis = explain(problem, result)
    statement = read_json(request)
    if problem.identity != inputs.fingerprint(packet, request):
        raise ValueError("Changed interpretation source")
    with _lock(root):
        return revise.record(
            root,
            "interpretation",
            {
                "selection": pin,
                "method": source(),
                "reading": statement["reading"],
                "limits": statement["limits"],
                **analysis,
            },
            verify,
        )
