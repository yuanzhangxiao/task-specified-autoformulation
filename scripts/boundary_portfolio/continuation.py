"""One coefficient-only diagnostic. Never change the accepted equations or terms."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite

import numpy as np

from scripts.feedback_paths import integrate
from scripts.function_revision import optimize
from scripts.graph_completion import offers, review
from scripts.graph_release import locks
from scripts.guarded_completion import diagnostic, gram
from scripts.guarded_completion import policy as guard
from scripts.joint_admission import admit, fit, local
from scripts.robust_transfer import backup, menu, solver
from scripts.robust_transfer.surgery import Seed
from scripts.verification_feedback import solver as cached

PRIOR = "prior"
LOSSES = {"resume": "levels", "coupled": "joint"}
ARMS = (PRIOR, *LOSSES)


def coordinates(t, f, offer, blocks):
    """Undo the actual ridge before taking Cholesky factors. No fresh projection."""
    all_indices = [i for b in blocks for i in b.terms]
    if len(set(all_indices)) != len(all_indices):
        raise ValueError("Repeated coordinate")
    mapping = gram.Map.make(t, f, offer, blocks)
    theta = np.asarray(offer.seed.theta, float)
    x = theta.copy()
    for q in blocks:
        idx = list(q.terms)
        i, j = np.tril_indices(q.order)
        z = np.empty((q.order, q.order))
        z[i, j] = z[j, i] = theta[idx] / q.weights()
        z -= np.eye(q.order) * gram.ridge(mapping.cap)
        x[idx] = np.linalg.cholesky(z)[i, j]
    if not np.isfinite(x).all() or (x < mapping.low).any() or (x > mapping.high).any():
        raise ValueError("Cannot recover bounded start")
    recovered = mapping.image(x)[0]
    delta = float(np.max(abs(recovered - theta) / np.maximum(1.0, abs(theta))))
    if not isfinite(delta) or delta > 1.0e-11:
        raise ValueError("Different start")
    return replace(mapping, x=x), delta


def solve(t, f, theta, waves, ref, loss):
    """Use both frozen objectives and retain the original optimizer cap."""
    kernel = integrate.Integrator(f, t.data.mesh, integrate.CHECK, tangent=True)
    obj = fit.Objective(t, f, kernel.run, waves, ref, loss)
    try:
        obj.fit(theta)
    except optimize.FAILURES as exc:
        obj.status = type(exc).__name__
    points = list(optimize._shortlist(obj.points))
    values = [q.loss for q in obj.points if q.feasible and isfinite(q.loss)]
    return locks.plain(
        {
            "objective": loss,
            "status": obj.status,
            "optimality": obj.optimality,
            "progress": optimize.progress(obj.points, obj.status),
            "work": obj.log() | {"audits": len(points)},
            "first_stable": values[0] if values else None,
            "best_stable": min(values, default=None),
            "audits": [solver.simulate(t, f, q) for q in points],
        }
    )


def measures(q, bounds):
    """The post-solve selector uses only measured, fine-grid quantities."""
    r = q["result"]
    levels = r["loss"]
    pairs = q["response"]["whole"]["mean_sq_error"]
    shape = q["shape"]["mse"]
    errors = np.array([levels, *r["per_target"], *r["per_event"], shape])
    if not np.isfinite([*errors, pairs]).all() or min(*errors, pairs) < 0:
        raise ValueError("Need finite losses")
    extra = np.maximum(0, np.sqrt(errors) - np.sqrt(bounds.budget(len(r["per_event"]))))
    cost = levels + 0.25 * (pairs + shape)
    return {
        "nmse": levels,
        "D": pairs,
        "S": shape,
        "worst": max(r["per_event"]),
        "merit": cost,
        "levels": levels + 0.25 * pairs,
        "joint": cost + float(24**2 * (extra @ extra)),
    }


def better(a, b):
    return b - a > 1e-10 * max(1.0, abs(a), abs(b))


def filter_point(judge, prior, offer, ref, q):
    """Require original admission plus the previous promoted model's commitments."""
    current = prior["selected"]
    if q["model"] != current["model"] or q["addition"] is not None:
        raise ValueError("Different structural hypothesis")
    if q["rejected"]:
        return None, ["rejected"]
    if q["result"].get("factor", 1) != 1:
        return None, ["other_precision"]
    old = measures(current, ref)
    reasons = list(q.get("reasons", []))
    if not q["admissible"]:
        reasons.append("ineligible")
    if not all(k in q for k in ("response", "shape")):
        return None, [*reasons, "missing_checks"]
    marks = measures(q, ref)
    reasons += admit.shape_veto(current["shape"], q["shape"])
    for i, (a, b) in enumerate(
        zip(current["shape"]["rows"], q["shape"]["rows"], strict=True)
    ):
        if (
            a["informative"]
            and a["captured"]
            and a["own_direction"]
            and not b["own_direction"]
        ):
            reasons.append("winner_sign_" + str(i))
    reasons.extend(
        k
        for k, v in diagnostic.losses(current["result"], q["result"]).items()
        if v["violation"]
    )
    if not backup.protects(current, q) or (
        prior["supported"] and not menu.supported(judge.problem, q)
    ):
        reasons.append("support")
    if not reasons:
        reasons += guard.preserve(judge.problem, judge.ev, offer.seed, q, current)
        if (
            review.package(judge.problem, prior, q)["alternatives"]
            != prior["alternatives"]
        ):
            reasons.append("reserve")
    if better(old["S"], marks["S"]):
        reasons.append("shape_increase")
    if not better(marks["merit"], old["merit"]):
        reasons.append("no_gain")
    return marks, sorted(set(reasons))


def run_arm(judge, prior, offer, ref, field, coordinates, arm, stamp, store, verify):
    t = judge.problem.data
    name = LOSSES[arm]
    result = cached.cached(
        store,
        stamp,
        lambda: solve(t, field, coordinates, judge.waves, ref, name),
        verify=verify,
    )
    if result["plan"] != stamp or result["objective"] != name:
        raise ValueError("Altered continuation")
    solver._check(t, offer.seed, result)
    trials = []
    winners = []
    for i, audit in enumerate(result["audits"]):
        point = review.point(judge.problem, offer, audit, arm + "-" + str(i))
        judge.qualify(point, offer)
        score, why = filter_point(judge, prior, offer, ref, point)
        trials.append({"scores": score, "failures": why, "point": point})
        if not why:
            winners.append((score["merit"], score["nmse"], point["slot"], point))
    q = min(winners)[-1] if winners else None
    charges = local._work(result, [rec["point"] for rec in trials])
    entry = {
        k: result[k]
        for k in (
            "objective",
            "plan",
            "artifact_sha256",
            "status",
            "optimality",
            "progress",
            "first_stable",
            "best_stable",
        )
    }
    return review.package(judge.problem, prior, q), entry | {
        "endpoints": trials,
        "work": charges,
    }


def offer(point, recipe):
    """Recover exactly one approved proposal from its original plan."""
    original = recipe["offer"]
    if (
        original["kind"] != point["source"]
        or original["seed"]["model"] != point["model"]
        or original["square"] is not None
        or point.get("addition") is not None
    ):
        raise ValueError("Changed offer")
    seed = Seed(**(original["seed"] | {"theta": point["result"]["theta"]}))
    blocks = tuple(
        gram.Block(tuple(v["terms"]), tuple(v["signs"]), v["order"])
        for v in recipe["blocks"]
    )
    return offers.Offer(point["source"], seed, original["score"]), blocks
