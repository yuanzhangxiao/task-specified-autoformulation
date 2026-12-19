"""A budgeted, continuous graph revision after fixed-response construction."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_training

from . import (
    basis,
    construct,
    flow_revision,
    flow_search,
    flow_solve,
    language,
    locks,
    portable,
)
from .flow_revision import signature as _signature
from .flow_terms import POLICY, geometry
from .search import Problem
from .topology import Graph


def implementation():
    return {
        "code": locks.revision(
            "flow_terms", "flow_solve", "flow_search", "flow_revision", "flow"
        ),
        "policy": locks.plain(POLICY),
        "base": portable.implementation(),
    }


def _roster(screens: list[dict]) -> list[dict]:
    """Give both sampling laws and different costs a chance at continuous fitting."""
    candidates = []
    all_models = []
    for screen in screens:
        options = sorted(screen["models"], key=lambda m: m["local"])
        all_models.extend(options)
        if not options:
            continue
        candidates.append(options[0])
        efficient = []
        best = np.inf
        for m in sorted(options, key=lambda m: (m["cost"], m["local"])):
            if m["local"] < best and m["local"] <= options[0]["local"] + 4.0:
                efficient.append(m)
                best = m["local"]
        candidates.extend(efficient[:2])
    # Retain low-cost challengers even if their fixed-rate seeds scored poorly.
    candidates.extend(sorted(all_models, key=lambda m: m["local"] + 0.3 * m["cost"]))
    unique = {}
    for m in candidates:
        unique.setdefault(_signature(m), m)
    return list(unique.values())[: POLICY["max_rollout_fits"] - 4]


def _refine(m, data, records):
    """Evaluate fixed-rate initialization and full-event continuous re-estimation."""

    def check(model):
        try:
            return flow_solve.verify(model, data, records)
        except (ArithmeticError, ValueError) as exc:
            return {"accepted": False, "reason": str(exc)}

    initial = check(m)
    try:
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            fitted = flow_solve.optimize(
                m, data, records, POLICY["stride"], POLICY["calls"]
            )
            audit = check(fitted)
            if "targets" in audit and (
                audit["accepted"]
                or all(
                    t["mesh"] < 0.02 and t["mean"] < 0.01
                    for t in audit["targets"].values()
                )
            ):
                second = flow_solve.optimize(
                    fitted, data, records, POLICY["verify"], POLICY["secondary_calls"]
                )
                new = check(second)
                used = fitted["evaluations"] + second["evaluations"]
                if new.get("mean", np.inf) <= audit["mean"] and (
                    new["accepted"] or not audit["accepted"]
                ):
                    fitted, audit = second, new
                fitted["evaluations"] = used
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        fitted = m | {"evaluations": None}
        audit = {"accepted": False, "reason": "unresolved fitting: " + str(exc)}
    if initial["accepted"] and (
        not audit["accepted"] or initial["mean"] < audit["mean"]
    ):
        fitted = m | {"evaluations": fitted["evaluations"]}
        audit = initial
    return {"model": fitted, "audit": audit, "initial": initial}


def _choose(
    trials: list, checker: Problem, c: dict, records: list, screen: list
) -> dict:
    verified = []
    for item in trials:
        raw = item["model"]
        eqs = raw["equations"]
        if not item["audit"]["accepted"]:
            continue
        if not checker.eligible(flow_search.graph(eqs)):
            raise ArithmeticError("A required path was lost")
        verified.append(item)
    work = {
        "rollout_fits": len(trials),
        "revisions": sum("edit" in t["model"] for t in trials),
        "fixed_starts_adequate": sum(t["initial"]["accepted"] for t in trials),
        "eligible": len(verified),
        "incomplete": any(
            a["status"] == "incomplete" for s in screen for a in s["passes"].values()
        ),
        "known_evaluations": sum(t["model"]["evaluations"] or 0 for t in trials),
        "unknown_evaluations": sum(t["model"]["evaluations"] is None for t in trials),
    }
    out = {"work": work, "model": None, "alternatives": [], "graph_review": None}
    if not verified:
        return out | {
            "route": "abstain",
            "reason": (
                "no admissible proposal within search budget"
                if not trials
                else "no verified joint fit within search budget"
            ),
        }
    # Spend at most 1% of the predeclared mean error budget to simplify.
    slack = 0.01 * np.mean(
        [
            min(construct.POLICY["goal"], r.limit / (len(r.initial) * r.scale**2))
            for r in records
        ]
    )
    best = min(t["audit"]["mean"] for t in verified)
    close = [t for t in verified if t["audit"]["mean"] <= best + slack]
    order = sorted(
        close,
        key=lambda t: (t["model"]["cost"], t["audit"]["mean"], _signature(t["model"])),
    )

    def expose(t):
        m = t["model"]
        possible = flow_search.graph(m["equations"]).support(frozenset(c["targets"]))
        return m | {
            "display": flow_solve.display(m),
            "units": "s = elapsed time / duration. signals divided by training scale",
            "graph_review": {
                "admissible": True,
                "facts": sorted(possible),
                **t["audit"],
            },
        }

    primary = expose(order[0])
    alternatives = [
        expose(t) for t in order[1:] if t["model"]["cost"] == primary["cost"]
    ][: POLICY["max_models"] - 1]
    warnings = []
    if alternatives:
        warnings.append("multiple competitive supports")
    if work["incomplete"]:
        warnings.append("local search incomplete")
    return out | {
        "model": primary,
        "alternatives": alternatives,
        "graph_review": primary["graph_review"],
        "route": "warning" if warnings else "original",
        "reason": ", ".join(warnings) or "passed continuous fit and replay",
    }


def _run(root: Path, pin: str, c: dict, train: list[dict]) -> dict:
    info = geometry(c, train, basis.settings(train, c))
    cuts = construct.compile_evidence(c, train)
    if "impossible" in cuts.report or "excluded" in cuts.report:
        return {
            "route": "abstain",
            "model": None,
            "alternatives": [],
            "reason": "public requirements or assumed error law disputed",
            "evidence": cuts.report,
            "work": {"rollout_fits": 0},
        }
    checker = Problem(Graph(), (), cuts.required, cuts.forbidden, cuts.statistical)
    data, records = flow_solve.prepare(c, info, train)
    screens = [
        locks.stage(
            root,
            "local-" + rule,
            pin,
            lambda rule=rule: flow_search.proposals(train, c, info, cuts, rule),
        )
        for rule in POLICY["conventions"]
    ]
    trials = []

    def append(s):
        if not checker.eligible(flow_search.graph(s["equations"])):
            raise ArithmeticError("Inadmissible proposal sent to fitting")
        m = s | {"contract": c, "settings": info}
        trial = locks.stage(
            root,
            f"fit-{len(trials):02}",
            content_hash([pin, m]),
            lambda: _refine(m, data, records),
        )
        trials.append(trial)

    for s in _roster(screens):
        append(s)
    for s in flow_revision.revisions(trials, checker, train)[
        : POLICY["max_rollout_fits"] - len(trials)
    ]:
        append(s)
    return _choose(trials, checker, c, records, screens) | {
        "evidence": cuts.report,
        "receipts": [content_hash(trial) for trial in trials],
    }


def fit(root: Path, prompt: str, rows: list[dict]) -> dict:
    train = orion_training.public_rows(prompt, rows)
    with _lock(root):
        code = implementation()
        public = content_hash([prompt, train])
        pin = locks.pin(root, {"public": public}, code)
        c = language.interpret(prompt, train)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                result = _run(root, pin, c, train)
            except (ArithmeticError, np.linalg.LinAlgError) as exc:
                result = {
                    "route": "abstain",
                    "model": None,
                    "alternatives": [],
                    "work": {},
                    "reason": "numerical failure: " + str(exc),
                }
        if implementation() != code:
            raise ValueError("Changed flow implementation")
        return sealed_write(
            root / "export.json",
            locks.plain(
                result
                | {
                    "plan": pin,
                    "public": public,
                    "engine": "continuous",
                    "semantics": content_hash(code),
                    "observation_scope": "training only",
                }
            ),
        )


def predict(choice: dict, events: list, *, alternative=0) -> list[dict]:
    if (
        choice["engine"] != "continuous"
        or choice["route"] not in ("original", "warning")
        or content_hash({k: v for k, v in choice.items() if k != "artifact_sha256"})
        != choice["artifact_sha256"]
        or choice["semantics"] != content_hash(implementation())
        or type(alternative) is not int
        or not 0 <= alternative <= len(choice["alternatives"])
    ):
        raise ValueError("A verified continuous model is required")
    model = [choice["model"], *choice["alternatives"]][alternative]
    if not model["graph_review"]["admissible"]:
        raise ValueError("Graph review incomplete")
    return flow_solve.predict(model, events)
