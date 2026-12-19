"""Minimax gain recovery after a bounded-error numerical abstention.

This extension reuses the fixed-delay dictionary, the same graph costs,
all public clauses, and the standard numerical and mechanism probes. It
cannot override a structural conflict, change a threshold or certify a
continuous-time equation from its discretized features.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts import orion_training

from . import (
    basis,
    construct,
    guard,
    language,
    locks,
    minimax,
    pipeline,
    portable,
    release,
)
from .search import Problem
from .topology import Graph

METHOD = "bounded-minimax-1"
POLICY = {"lp_limit_per_output": 128, "engine": METHOD}


def implementation():
    return {
        "code": locks.revision("bounded", "minimax"),
        "guard": guard.implementation(),
        "pipeline": pipeline.implementation(),
        "policy": POLICY,
    }


def permitted(original: dict, c: dict) -> bool:
    return bool(
        c["error_bounds"]
        and original["engine"] == "continuous"
        and original["route"] == "abstain"
        and original["expanded"]
        and original["choice"]["model"] is None
        and original["inference"]["status"] == "no_declared_noise_law"
        and not {"excluded", "impossible"}.intersection(
            original["choice"].get("evidence", {})
        )
    )


def _step(c, rows, settings, earlier, target, constraints):
    """Fit the first feasible cost level in a fixed numerical dictionary."""
    policy = construct.POLICY
    obs = construct.outcome(c, rows, target)
    measurements = np.concatenate(
        [np.array(r["targets"][target][1:], float) for r in rows]
    )
    rules = basis.vocabulary(c, settings, target, expanded=True)
    matrix = basis.features(rows, c, settings, rules, earlier, policy["verify"])
    selected, nomination = construct._nominate(
        matrix, obs.change, rules, policy["width"]
    )
    menu = [rules[j] for j in selected]
    matrix = matrix[:, selected]
    problem = Problem(
        construct.full_graph(earlier) | basis.base(target),
        tuple(t.edit(target) for t in menu),
        *constraints.per_target(target),
    )
    data = minimax.Matrix(matrix, measurements, obs.initial, obs.bound)
    feasible = {}

    def approve(index, gains):
        ts = [menu[j] for j in index]
        if not construct.active(ts, gains):
            return False
        block = matrix[:, index]
        norms = np.linalg.norm(block, axis=0)
        if index and (
            len(index) > len(block)
            or np.any(norms == 0)
            or np.linalg.cond(block / norms) > policy["condition"]
            or np.min(norms * abs(np.asarray(gains)))
            < policy["min_relative_gain"] * obs.scale
        ):
            return False
        values = obs.initial + block @ np.array(gains, float)
        diff = measurements - values
        if (
            not np.isfinite(values).all()
            or np.max(abs(diff)) > obs.bound
            or (obs.domain == "positive" and np.min(values) <= 0.0)
            or (obs.domain == "nonnegative" and np.min(values) < 0.0)
        ):
            return False
        mean, worst = obs.scores(diff)
        feasible[index] = {
            "output": target,
            "terms": [t.key() for t in ts],
            "gains": list(gains),
            "cost": problem.cost(index),
            "mean_nmse": mean,
            "worst_nmse": worst,
        }
        return True

    answers, diagnostics = minimax.solve(
        problem,
        data,
        max_terms=policy["terms"],
        limit=policy["cost"],
        nodes=policy["nodes"],
        attempts=POLICY["lp_limit_per_output"],
        approve=approve,
    )
    ranked = sorted(
        [feasible[k] for k in answers],
        key=lambda e: (e["cost"], e["mean_nmse"], e["terms"]),
    )
    return {
        "chosen": ranked[0] if ranked else None,
        "dictionary": [t.key() for t in menu],
        "nomination": nomination,
        "diagnostics": diagnostics,
        "conditioned_on": content_hash(earlier),
        "scope": "Fixed numerical columns and upstream outputs at the audit mesh.",
    }


def _search(root, pin, c, rows):
    constraints = construct.compile_evidence(c, rows)
    if {"impossible", "excluded"}.intersection(constraints.report):
        raise ValueError("Conflicting requirements")
    settings = basis.settings(rows, c)
    earlier = []
    passes = {}
    for i, target in enumerate(c["targets"]):

        def perform(y=target):
            return _step(c, rows, settings, earlier, y, constraints)

        step = locks.stage(root, f"output-{i}", content_hash([pin, earlier]), perform)
        passes[target] = [step["diagnostics"]]
        if step["chosen"] is None:
            return {
                "models": [],
                "passes": passes,
                "reason": "no verified bounded fit in nominated terms",
            }
        earlier.append(step["chosen"])
    problem = Problem(Graph(), (), constraints.required, constraints.forbidden)
    if not problem.eligible(construct.full_graph(earlier)):
        raise ArithmeticError("Joint path check failed")
    return {"contract": c, "settings": settings, "models": [earlier], "passes": passes}


def fit(root: Path, original: dict, prompt: str, rows: list[dict]) -> dict:
    """Never edit the original abstention or identify this as release 2's decision."""
    train = orion_training.public_rows(prompt, rows)
    c = language.interpret(prompt, train)
    source = content_hash([prompt, train])
    if (
        not release._verified(original)
        or original["protocol"] != pipeline.VERSION
        or not original["training_only"]
        or original["public"] != source
        or original["semantics"] != content_hash(pipeline.implementation())
        or not permitted(original, c)
    ):
        raise ValueError("Require a bounded, undisputed, matching numerical abstention")
    code = implementation()
    with _lock(root):
        pin = locks.pin(
            root, {"public": source, "base": original["artifact_sha256"]}, code
        )
        try:
            with np.errstate(invalid="raise", over="raise", divide="raise"):
                found = _search(root, pin, c, train)
                decision = portable.select(found, train)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
            found = {"passes": {}}
            decision = {
                "route": "abstain",
                "model": None,
                "alternatives": [],
                "work": {},
                "reason": "unresolved bounded calculation " + type(e).__name__,
            }
        if decision["model"] is not None:
            decision.update(route="warning", reason="bounded coefficient recovery")
        if implementation() != code:
            raise ValueError("Changed bounded method")
        return sealed_write(
            root / "choice.json",
            locks.plain(
                decision
                | {
                    "public": source,
                    "engine": "portable",
                    "fit_method": METHOD,
                    "plan": pin,
                    "base": original["artifact_sha256"],
                    "passes": found["passes"],
                    "semantics": content_hash(portable.implementation()),
                    "procedure": content_hash(code),
                    "training_only": True,
                }
            ),
        )


def _issued(choice):
    if (
        not release._verified(choice)
        or choice.get("fit_method") != METHOD
        or choice.get("procedure") != content_hash(implementation())
        or choice.get("alternatives") != []
        or choice.get("engine") != "portable"
        or choice.get("route") != "warning"
        or choice.get("training_only") is not True
        or not choice.get("model")
        or not choice["model"]["graph_review"]["admissible"]
    ):
        raise ValueError("Expected verified minimax recovery")
    return choice["model"]


def review(choice: dict, prompt: str, rows: list[dict]) -> dict:
    """Apply exactly the fixed-equation guard without forging a legacy receipt."""
    outcome = {
        "export": choice["artifact_sha256"],
        "version": guard.VERSION,
        "scope": "public_paths_and_finite_grid",
    }
    try:
        model = _issued(choice)
        train = orion_training.public_rows(prompt, rows)
        if choice["public"] != content_hash([prompt, train]):
            raise ValueError("training_complement_mismatch")
        c = language.interpret(prompt, train)
        item = guard._alternative(
            choice, model, 0, c, guard._clauses(prompt, c), [inputs(r) for r in train]
        )
        return locks.plain(
            outcome
            | {
                "verdict": item["verdict"],
                "reasons": item["reasons"],
                "alternatives": [{"alternative": 0, **item}],
            }
        )
    except guard.replay.FAILURES as e:
        return outcome | {
            "verdict": "abstain",
            "reasons": [guard._reason(e)],
            "alternatives": [],
        }


def predict(choice: dict, events: list[dict], *, alternative: int = 0) -> list[dict]:
    model = _issued(choice)
    if (
        type(alternative) is not int
        or alternative != 0
        or not isinstance(events, list)
        or not events
    ):
        raise ValueError("Expected primary and nonempty event list")
    return [guard.replay.singleton(choice, model, 0, e) for e in events]
