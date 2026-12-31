"""One immutable nonlinear fit. An inactive endpoint can seed but never win."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from scripts.feedback_paths import integrate
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import audit, field, optimize, screen
from scripts.graph_release import locks
from scripts.joint_fitting import recovery
from scripts.model_discovery.inputs import Problem
from scripts.process_evidence import loss
from scripts.verification_feedback import solver as cache

from . import models
from .surgery import Seed


def simulate(t, f, p) -> dict:
    """Only numerical failures become an ineligible, explicitly recorded point."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return recovery.assess(t.brief, t.data, f, p)
    except optimize.FAILURES as exc:
        return {"theta": p.tolist(), "issues": [type(exc).__name__]}


def run(t, seed: Seed) -> dict:
    """Identical bounded work unit for original, warm function and reduced graphs."""
    f = models.build(t.brief, seed.model, seed.addition)
    start = models.allowed(t, f, seed.theta, seed.addition is not None)
    lo, hi = field.bounds(f, t.data, seed.addition is not None)
    kernel = integrate.Integrator(f, t.data.mesh, integrate.CHECK, tangent=True)
    job = loss.Fit(t.data, f, kernel.run, [], optimize.LIMIT)
    try:
        job.solve(start, lo, hi)
    except optimize.FAILURES as exc:
        job.status = type(exc).__name__
    audits = [simulate(t, f, p) for p in optimize._shortlist(job.points)]
    return {
        "work": job.log() | {"audits": len(audits)},
        "progress": optimize.progress(job.points, job.status),
        "audits": audits,
    }


def _check(t, seed: Seed, obj: dict):
    """Reverify eligibility, including failed endpoints used for initialization."""
    work = obj["work"]
    if (
        work["cap"] != optimize.LIMIT
        or not 0 <= work["calls"] <= optimize.LIMIT
        or not 0 <= len(obj["audits"]) == work["audits"] <= optimize.AUDITS
    ):
        raise ValueError("Mismatched optimization budget")
    f = models.build(t.brief, seed.model, seed.addition)
    models.allowed(t, f, seed.theta, seed.addition is not None)
    for v in obj["audits"]:
        point = models.allowed(t, f, v["theta"], seed.addition is not None)
        if simulate(t, f, point) != v:
            raise ValueError("Audit vector did not replay")


def _ablate(t, seed: Seed, result: dict) -> list[dict]:
    """A newly inserted driver and a retained expression have separate tests."""
    cases = []
    if seed.link:
        i = seed.link["index"]
        u, v = seed.link["source"], seed.link["target"]
        edge = any(
            e["source"] == u and e["target"] == v and e["active"]
            for e in result["edges"]
        )
        cases.append(("input", i, edge))
    if seed.addition is not None:
        cases.append(("function", len(result["theta"]) - 1, True))
    tests = []
    for name, i, edge in cases:
        p = np.array(result["theta"])
        gain = abs(float(p[i]))
        if name == "function":
            p = p[:-1]
            base = models.build(t.brief, seed.model, None)
        else:
            p[i] = 0
            base = models.build(t.brief, seed.model, seed.addition)
        alt = simulate(t, base, p)
        delta = alt.get("loss")
        if delta is not None:
            delta -= result["loss"]
        # Same conventions as function_revision and protected_functions.
        passed = bool(edge and gain > 1e-10 and (alt["issues"] or delta > 1e-12))
        tests.append(
            {
                "term": name,
                "index": i,
                "active": edge,
                "gain": gain,
                "issues": alt["issues"],
                "loss_change": delta,
                "passed": passed,
            }
        )
    return tests


def violations(before: dict, after: dict) -> list[str]:
    """Shared binding and trajectory vetoes, separate from the loss hurdle."""
    raw = audit.compare(before, after, larger=False)
    return [s for s in raw["reasons"] if s != "insufficient_reduction"]


def guard(before: dict, after: dict, *, link: bool, reduced: bool) -> str | None:
    x = before["result"]["loss"]
    change = x - after["result"]["loss"]
    if link and change <= screen.margin(x):
        return "insufficient_link_gain"
    if not link and reduced and -change > tolerance(x):
        return "not_a_near_tie"
    if not link and not reduced and change <= 1e-12:
        return "insufficient_reduction"
    return None


def tolerance(loss: float):
    return max(1e-6, 0.01 * loss)


def size(point: dict) -> tuple[int, int, int]:
    if "model" in point:
        return (
            len(point["model"]["hidden"]),
            len(point["model"]["flows"]) + int(point["addition"] is not None),
            len(point["result"]["theta"]),
        )
    return (*point["review"]["cost"][:2], len(point["result"]["theta"]))


def choose(parent: dict, slots: list[dict]) -> dict:
    """A smaller equation can win a narrow tie. A worse equal-size fit cannot."""
    options = [parent, *(v for v in slots if v["admissible"])]
    minimum = min(o["result"]["loss"] for o in options)
    keep = [o for o in options if o["result"]["loss"] <= minimum + tolerance(minimum)]
    return min(keep, key=lambda o: (size(o), o["result"]["loss"]))


@dataclass
class Search:
    """Different policies share a receipt only for exactly the same optimization."""

    problem: Problem
    root: Path
    pin: str
    verify: bool

    def trial(self, slot: str, seed: Seed, parent: dict, protect: list[dict]):
        t = self.problem.data
        floor = models.floor(t, seed.model)
        stamp = ids.content_hash([self.pin, seed.identity()])
        numeric = cache.cached(
            self.root / "fits", stamp, lambda: run(t, seed), verify=self.verify
        )
        if numeric["plan"] != stamp:
            raise ValueError("Substituted numerical request")
        _check(t, seed, numeric)
        measured = [v for v in numeric["audits"] if "loss" in v]
        endpoint = min(measured, key=lambda r: r["loss"], default=None)
        best = min(
            (v for v in measured if not v["issues"]),
            key=lambda r: r["loss"],
            default=None,
        )
        continuation = replace(seed, theta=endpoint["theta"]) if endpoint else seed
        point = {
            "slot": slot,
            "source": "graph_reduction"
            if seed.cut
            else "direct"
            if seed.link
            else "polish",
            "receipt": numeric[ids.DIGEST],
            "stamp": stamp,
            "work": numeric["work"],
            "progress": numeric["progress"],
            "seed": asdict(seed),
            "floor": floor,
            "model": seed.model,
            "addition": seed.addition,
            "result": best,
            "review": None,
            "ablation": [],
            "guards": [],
            "initializer": endpoint,
        }
        causes = []
        if best is None:
            causes.append("unqualified_fit")
        else:
            try:
                point["review"] = models.review(
                    self.problem, seed.model, seed.addition, best
                )
            except optimize.FAILURES as exc:
                causes.append("unresolved_review_" + type(exc).__name__)
            point["ablation"] = _ablate(t, seed, best)
            causes.extend(
                "inactive_" + a["term"] for a in point["ablation"] if not a["passed"]
            )
            reason = guard(parent, point, link=bool(seed.link), reduced=bool(seed.cut))
            if reason:
                causes.append(reason)
            if point["review"] is not None:
                for other in [parent, *protect]:
                    lost = violations(other, point)
                    point["guards"].append({"against": other["slot"], "lost": lost})
                    causes.extend(lost)
        point.update(admissible=not causes, reasons=sorted(set(causes)))
        return locks.plain(point), continuation
