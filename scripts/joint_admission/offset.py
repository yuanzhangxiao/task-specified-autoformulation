"""Algebraic sensitivity on fixed training curves only.

No new starting vectors, integration of a modified field or comparison by
omission scores. A diagnostic for a particular limitation of a basis.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths import graph
from scripts.graph_release import locks
from scripts.guarded_completion import diagnostic
from scripts.information_revision import upstream
from scripts.information_revision.intervals import Intervals
from scripts.model_discovery import inputs
from scripts.scratch_transfer import registry

from . import admit, features, fit, method, policy, proof


def gap(form: dict) -> dict:
    """Complete squares in all nonconstant coordinates with exact fractions."""
    a = form["axes"]
    if (
        not a
        or a[0] != "1"
        or len(a) != len(set(a))
        or len(form["matrix"]) != len(a)
        or any(len(row) != len(a) for row in form["matrix"])
    ):
        raise ValueError("Expected a square augmented form with leading constant")
    n = len(a) - 1
    order = [*range(1, n + 1), 0]
    q = [[Q(form["matrix"][i][j]) for j in order] for i in order]
    if any(row != list(col) for row, col in zip(q, zip(*q, strict=True), strict=True)):
        raise ValueError("Expected symmetry")
    orig = q
    eliminated = []
    for i in range(n):
        pivot = q[0][0]
        tail = q[0][1:]
        if pivot < 0 or (pivot == 0 and any(tail)):
            return {
                "finite": False,
                "direction": a[i + 1],
                "reason": "negative_curvature_or_flat_drift",
            }
        row = [k / pivot if pivot else Q() for k in tail]
        eliminated.append(row)
        q = [[x - r[0] * v for x, v in zip(r[1:], row, strict=True)] for r in q[1:]]
    minimum = q[0][0]
    x = [Q(1)]
    for row in reversed(eliminated):
        x.insert(0, -sum((u * v for u, v in zip(row, x, strict=True)), Q()))
    if not all(
        sum(u * v for u, v in zip(row, x, strict=True)) == 0 for row in orig[:-1]
    ) or minimum != sum(u * v for u, v in zip(orig[-1], x, strict=True)):
        raise ArithmeticError("Invalid exact minimum")
    amount = max(Q(), -minimum)
    rounded = float(amount)
    if Q.from_float(rounded) < amount:
        rounded = math.nextafter(rounded, math.inf)
    if not math.isfinite(rounded) or Q.from_float(rounded) < amount:
        raise ArithmeticError("No finite upward approximation")
    return {
        "finite": True,
        "minimum": float(minimum),
        "addition_up": rounded,
        "exact": str(amount),
        "at": dict(zip(a[1:], map(float, x[:-1]), strict=True)),
    }


def simple_sink(raw: dict, tgt: str, params: list) -> float | None:
    """Require scalar decay and no dependence on that level in any other rate."""
    loss = Q()
    for i, f in enumerate(raw["flows"]):
        if tgt not in f["factors"]:
            continue
        if (
            f["shape"] != "level"
            or f["factors"] != [tgt]
            or len(f["effects"]) != 1
            or f["effects"][0][1:] != tgt
        ):
            return
        loss += Q(params[i]) * (1 if f["effects"][0][0] == "-" else -1)
    if loss > 0:
        return float(loss)


def slope(raw: dict, role: str) -> str:
    """Minimum order among individual terms, before any cancellation."""
    minimum = None
    for f in raw["flows"]:
        if not any(role == e[1:] for e in f["effects"]):
            continue
        a = f["factors"]
        if role in a[1:] or (a and role == a[0] and f["shape"] != "inhibit"):
            continue
        order = (
            len(a)
            + {
                "level": 0,
                "inhibit": -1,
                "hill": 1,
                "sat": 0,
                "sin": 0,
                "tanh": 0,
                "log": 0,
            }[f["shape"]]
        )
        minimum = order if minimum is None else min(order, minimum)
    return (
        "zero"
        if minimum is None
        else "flat"
        if minimum >= 2
        else "linear"
        if minimum == 1
        else "constant"
    )


def diagnostic_shift(t, point: dict, target: str, add: float, k: float) -> dict:
    """Analytic perturbation of existing curves at elapsed times in solver units."""
    y = fit.values(t, point)
    w = features.Waves(Intervals(t))
    before = t.loss(y)
    a = w.report(t, y)
    times = (
        np.concatenate([np.asarray(r["time"])[1:] - r["time"][0] for r in t.rows])
        / t.data.info["duration"]
    )
    change = (-add / k) * np.expm1(-k * times)
    d = t.brief.y.index(target)
    z = y.copy()
    z[d] += change
    b = w.report(t, z)
    after = t.loss(z)
    diff = w.project((z - y) * w.weight)
    matched = diff[y.size :]
    if (
        not np.isfinite(change).all()
        or not matched.size
        or np.max(np.abs(matched)) >= 1e-12
    ):
        raise ArithmeticError("Missing or nonidentical paired displacement")
    return {
        "size": len(point["model"]["flows"]),
        "cap": graph.MAX_FLOWS,
        "decay": k,
        "upper_bound": add / k,
        "max_displacement": float(change.max()),
        "max_sd": float(change.max() * w.weight[d, 0]),
        "max_paired_sd": float(np.max(abs(matched))),
        "limits": diagnostic.losses(before, after),
        "captures": [a["captured"], b["captured"]],
        "shape": [a["mse"], b["mse"]],
        "veto_features": admit.shape_veto(a, b),
    }


def process(t, point: dict, proposals: dict) -> dict:
    """Separate unsupported boundary sources from unbounded or finite gaps."""
    raw = point["model"]
    info = proof.inspect(t, point)
    out = {}
    for role, face in info.get("faces", {}).items():
        if role not in t.brief.y:
            continue
        counts = Counter(
            slope(row["offer"]["seed"]["model"], role)
            for group in proposals.values()
            for row in group
        )
        r = out[role] = {"menu": dict(counts), "order": slope(raw, role)}
        if face["nonnegative"] or face["unknown"]:
            r["reason"] = "not_an_unrestricted_quadratic"
            continue
        r["gap"] = g = gap(face["quadratic"])
        r["quadratic"] = face["quadratic"]
        k = simple_sink(raw, role, point["result"]["theta"])
        if k and g["finite"] and g["addition_up"] > 0:
            r["displacement"] = diagnostic_shift(t, point, role, g["addition_up"], k)
    return out


def run(root: Path, public: Path, pin: str, dest: Path, *, verify=False):
    """No use of unobserved requests, fitted alternatives or fold scores."""
    lock = p.load(root / "training/lock.json", pin)
    if lock["method"] != p.digest(method.version()):
        raise ValueError("Different release")
    roster = registry.cases(public, lock["manifest"])
    jobs = {}
    for job, entry in sorted(lock["jobs"].items(), reverse=verify):
        home = root / "jobs" / job
        case = p.load(home / "case.json", entry["decision"])
        if "full" not in case["completion"]:
            continue
        item = roster[job.split("/")[0]]
        problem = inputs.load(*registry.public_paths(public, item))
        if problem.identity != case["inputs"]:
            raise ValueError("Different training packet")
        original = upstream.model(home, case, policy.PRIOR)["selected"]
        data = p.load(home / "full/results.json", case["completion"]["full"]["result"])
        plan = p.load(home / "full/plan.json", data["plan"])
        jobs[job] = process(problem.data, original, plan["proposals"])
    return p.save(
        dest / "index.json",
        locks.plain(
            {
                "source": p.sha(Path(__file__)),
                "training": pin,
                "jobs": jobs,
            }
        ),
        verify=verify,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("root", "public", "pin", "dest"):
        parser.add_argument("--" + k, required=True, type=str if k == "pin" else Path)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
