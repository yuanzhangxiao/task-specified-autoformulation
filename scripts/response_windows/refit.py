"""Fit a signed activation loop to early, late, and complete paired changes."""

from __future__ import annotations

from math import sqrt
from statistics import stdev

import numpy as np
from scipy.optimize import least_squares

from autoformalism.staged_topology import content_hash
from scripts.orion_cycles import model as loop
from scripts.orion_cycles.shoot import Shooting

from .loss import Aligned, Contrasts, build

ARMS = ("level", "whole", "prefix")
STAGES = ((2, 100), (4, 40))


def parameter_point(model):
    return np.array([model["parameters"][name] for name in loop.NAMES])


def optimize(
    sim: Shooting, pairs: Contrasts, start, indices, arm: str, weight: float, cap: int
) -> dict:
    """Treat the matrix of contrast residuals as fixed during optimization."""
    op = {"prefix": pairs.prefix, "whole": pairs.full, "level": None}[arm]
    if not np.array_equal(sim.y, pairs.truth):
        raise ValueError("The fitting rows changed order")
    size = len(sim.y) + (0 if op is None else op.shape[0])
    memory = {}
    p = np.array(start, dtype=float)

    def residual(x):
        p[indices] = x
        try:
            y, j = sim.evaluate(p)
            err = y - sim.y
            resid = sim.w * err
            jac = sim.w[:, None] * j[:, indices]
            if op is not None:
                resid = np.r_[resid, sqrt(weight) * (op @ err)]
                jac = np.vstack([jac, sqrt(weight) * (op @ j[:, indices])])
            if not np.isfinite(resid).all() or not np.isfinite(jac).all():
                raise ValueError("Non-finite fit")
        except (ValueError, ArithmeticError):
            if not memory:
                raise
            memory["bad"] += 1
            memory["jac"] = np.zeros((size, len(indices)))
            return np.full(size, 1e30)
        memory["jac"] = jac
        memory.setdefault("bad", 0)
        return resid

    try:
        result = least_squares(
            residual,
            p[indices],
            jac=lambda x: memory["jac"],
            bounds=(loop.LOW[indices], loop.HIGH[indices]),
            x_scale="jac",
            max_nfev=cap,
            ftol=1.0e-8,
        )
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return {"failure": str(exc)}
    p[indices] = result.x
    return {
        "point": p.tolist(),
        "converged": bool(result.success),
        "evaluations": int(result.nfev),
        "bad": memory["bad"],
        "indices": indices,
        "arm": arm,
        "weight": weight,
        "cost": float(2 * result.cost),
        "status": result.message,
    }


def inspect(judge, pairs: Contrasts, point) -> dict:
    """Use a common independent fine grid for level and paired errors."""
    y = judge.sim.evaluate(point)[0]
    actual = judge.assess(point)
    fine = [loop.checked(e, point)[0][1:] for e in judge.data]
    gap = float(np.max(np.abs(y - np.concatenate(fine))))
    if gap > 1e-3:
        raise ValueError("Disagreement between fitting and fine integration")
    errors = [
        float(np.mean((x - e.y[1:]) ** 2))
        for x, e in zip(fine, judge.data, strict=True)
    ]
    return {
        "level": float(np.mean(errors)),
        "sem": stdev(errors) / sqrt(len(errors)),
        "events": errors,
        "stress": actual,
        "gap": gap,
        **pairs.describe(np.concatenate(fine)),
    }


def judge_one(base: dict, x: dict, arm: str, weight: float) -> dict:
    """A lower training loss cannot by itself justify losing a working response."""
    lost = [
        i
        for i, (a, b) in enumerate(zip(base["aligned"], x["aligned"], strict=True))
        if a and not b
    ]
    reasons = ["reversed_pair"] if lost else []
    if x["level"] > base["level"] + base["sem"]:
        reasons.append("higher_level_error")
    if x["stress"]["risk"] > base["stress"]["risk"] + base["sem"]:
        reasons.append("higher_risk")
    if arm != "level" and x[arm] >= base[arm]:
        reasons.append("no_response_gain")

    def loss(item):
        return item["level"] + (weight * item[arm] if arm != "level" else 0.0)

    if loss(x) >= loss(base):
        reasons.append("no_joint_gain")
    return {"accept": not reasons, "lost": lost, "reasons": reasons, "loss": loss(x)}


def _update(old, report, fit, audit, effort):
    p = fit["point"]
    params = dict(zip(loop.NAMES, p, strict=True))
    saved = {k: v for k, v in old.items() if k != "artifact_sha256"}
    return loop._seal(
        saved
        | {
            "parameters": params,
            "optimizer": {k: v for k, v in fit.items() if k != "point"}
            | {"selection": report["stress"]},
            "work": {"parent": old["work"], "extra_evaluations": effort},
            "audit": audit,
            "training_nmse": report["level"],
            "converged": fit["converged"],
            "route": "response_" + fit["arm"],
        }
    )


def compare(rows: list[dict], model: dict, checkpoint) -> dict:
    """Hold model, inputs, starts, grid, per-stage caps and parameter bounds fixed."""
    src, target, scales, raw = loop.prepare(rows)
    data, signs = loop.phase._oriented(raw)
    if (src, target, scales, signs) != (
        model["input"],
        model["target"],
        model["scales"],
        model["orientation"],
    ) or content_hash(
        {k: v for k, v in model.items() if k != "artifact_sha256"}
    ) != model["artifact_sha256"]:
        raise ValueError("Parent is incompatible with the supplied data")
    pairs = build([Aligned(e.t, e.u, e.y) for e in data])
    judge = loop.search.Judge(data)
    original = parameter_point(model)
    pinned = loop.start_evidence(data)["decay"] is not None
    live = [i for i in range(len(original)) if i != 1 or not pinned]
    before = inspect(judge, pairs, original)
    if abs(before["level"] - model["training_nmse"]) > 1e-9:
        raise ValueError("Parent fitting error changed")
    options = {"parent": "parent"}
    trials = {"parent": {"model": model, "report": before}}
    work = {}
    errors = {}
    sims = {2: judge.sim}
    for arm in ARMS:
        weight = (
            0.0 if arm == "level" or not before[arm] else before["level"] / before[arm]
        )
        work[arm] = 0
        options[arm] = options["raw_" + arm] = "parent"
        if (
            not pairs.links
            or before["level"] <= 1e-16
            or (arm != "level" and not weight)
        ):
            continue
        p = original
        for factor, cap in STAGES:
            key = f"{arm}-{factor}"
            if factor not in sims:
                sims[factor] = Shooting(data, factor)

            def fit(x=p, op=sims[factor], a=arm, w=weight, budget=cap):
                return optimize(op, pairs, x, live, a, w, budget)

            result = checkpoint(key, fit)
            if "failure" in result:
                errors[key] = result["failure"]
                break
            p = np.array(result["point"])
            work[arm] += result["evaluations"]
            try:
                info = inspect(judge, pairs, p)
                audit = judge.certify(p.tolist())
            except (ValueError, ArithmeticError) as exc:
                errors[key] = str(exc)
                continue
            verdict = judge_one(before, info, arm, weight)
            trials[key] = {
                "model": _update(model, info, result, audit, work[arm]),
                "report": info,
                "decision": verdict,
            }
            options["raw_" + arm] = key
            old = options[arm]
            if verdict["accept"] and (
                old == "parent" or verdict["loss"] < trials[old]["decision"]["loss"]
            ):
                options[arm] = key
    return {
        "choices": options,
        "trials": trials,
        "work": work,
        "failures": errors,
        "pairs": pairs.links,
        "skipped": pairs.skipped,
        "scientific_assessment": "unresolved",
    }
