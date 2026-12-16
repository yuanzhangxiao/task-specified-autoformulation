"""Conditional exclusions for matched inputs of a shared two-state decay block.

The block can be recognized before fitting. A conflict is relative to a
specific replay's event limit, so compute it only after that limit exists.
"""

from __future__ import annotations

import math
from fractions import Fraction

from autoformalism.research import decay_structure, fit_contrasts, fit_protection
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.research.insulin_dose_bound import DoseBound
from autoformalism.research.insulin_rate_exclusion import cover
from autoformalism.research.insulin_tail_bound import TailBound
from autoformalism.staged_topology import content_hash

PROTOCOL = "shared-decay-conflict-1"


def inventory(contract: dict, spec: dict) -> list[dict]:
    """Record the recognized upstream blocks, independently of training values."""
    return [
        block
        for y in sorted(contract["targets"])
        if (block := decay_structure.recognize(spec, y)) is not None
    ]


def _difference(on, off) -> list[Fraction]:
    return [Fraction(b) - Fraction(a) for b, a in zip(on, off, strict=True)]


def _tail_start(a, b, block: dict, driver: str) -> int | None:
    """Locate the longest post-initial suffix with all control sources constant."""

    def signals(r):
        return r.inputs | r.auxiliaries

    sources = set(block["forcing"])
    left, right = signals(a), signals(b)
    if sources - left.keys() - a.covariates.keys() or driver not in sources:
        return None
    i = 1
    for name in sorted(sources & left.keys()):
        v = left[name]
        if name != driver and v != right[name]:
            return None
        for j in range(len(v) - 2, i - 1, -1):
            if v[j] != v[-1]:
                i = j + 1
                break
    return i


def _limits(n: int, scale: float, cap: float) -> float:
    """Round up so the tail alone receives at least the entire event budget."""
    allowed = Fraction(cap) * (n - 1) * Fraction(scale) ** 2
    radius = math.sqrt(float(allowed))
    if not math.isfinite(radius) or radius == 0:
        raise ArithmeticError("Unresolved event radius")
    if Fraction(radius) ** 2 < allowed:
        radius = math.nextafter(radius, math.inf)
    if Fraction(radius) ** 2 < allowed:
        raise ArithmeticError("Insufficient scale precision")
    return radius


def _prove(block, a, b, driver, start, sd, cap) -> dict:
    """Only a complete closed cover establishes the conditional conflict."""
    n = len(a.time)
    if n > 1024 or b.time != a.time or a.covariates != b.covariates:
        return {"reason": "unaligned or oversized pair"}
    if len(set(_difference(a.time[1:], a.time[:-1]))) != 1:
        return {"reason": "nonuniform grid"}

    def initial(r):
        return (
            {"t": r.time[0]}
            | r.covariates
            | {k: v[0] for k, v in (r.inputs | r.auxiliaries | r.targets).items()}
        )

    left, right = initial(a), initial(b)
    if any(k not in left or left[k] != right[k] for k in block["initial_reads"]):
        return {"reason": "unequal or unavailable initializer readings"}
    i = _tail_start(a, b, block, driver)
    if i is None or n - i < 5:
        return {"reason": "unmatched forcing or insufficient constant tail"}
    u = _difference(b.inputs[driver], a.inputs[driver])
    if max(u) <= 0:
        u = [-v for v in u]
    if not (0 < start < n and u[start] > 0 and not any(u[:start]) and min(u) >= 0):
        return {"reason": "requires a one-sided input change from a common start"}
    y = block["target"]
    d = _difference(b.targets[y], a.targets[y])
    if not any(d[start:]):
        return {"reason": "no post-intervention signal"}
    radius = _limits(n, sd, cap)
    tail = TailBound(a.targets[y][i:], radius)
    required = POLICY["max_relative_rmse"]
    info = {
        "tail_index": i,
        "tail_time": a.time[i],
        "step": a.time[1] - a.time[0],
        "scale": sd,
        "event_nmse_cap": cap,
        "tail_norm_allowed": radius,
        "waveform_limit": required,
        "covers": [],
    }
    # Try an informative margin, then the actual criterion. Failure to
    # separate at one margin says nothing about the smaller margin.
    for limit in (min(1.0, 1.25 * required), required):
        proof = cover(tail, DoseBound(d, u, limit))
        leaves = proof.pop("leaves")
        proof["leaves"] = {"control": leaves["meal"], "response": leaves["dose"]}
        info["covers"].append(proof | {"limit": limit})
        if proof["excluded"] and not proof["leaves"]["response"]:
            return info | {
                "status": "control_excluded",
                "reason": "the control tail alone rules out this event budget",
            }
        if proof["excluded"]:
            return info | {
                "status": "excluded",
                "waveform_floor": limit,
                "reason": "control event and matched response cannot both pass",
            }
    return info | {"reason": "unresolved rate boxes"}


def assess(contract: dict, spec: dict, train: list[dict], report: dict) -> dict:
    """Use mandatory, informative failed contrasts from the internal fit report.

    Numerical convergence is deliberately separate. The stated cap and the
    reported constraints are conditional on the supplied training reference.
    """
    rows = {r.trajectory_id: r for r in solver._rows(train, "train")}
    blocks = {b["target"]: b for b in inventory(contract, spec)}
    fit = report["fit"]
    if (
        fit["graph_sha256"] != content_hash(spec["graph"])
        or fit["formula_sha256"]
        != content_hash(solver.validate_formula(spec["graph"], spec["formula"]))
        or set(rows) != report["events"].keys()
        or report["contrasts"]["scope"]
        != fit_contrasts.scope(contract, train, fit["scales"])
    ):
        raise ValueError("Mismatched decay reference")
    pairs = sorted(
        (
            p
            for p in report["contrasts"]["pairs"]
            if p["mandatory"] and p["informative"] and not p["adequate"]
        ),
        key=lambda p: (-p["error_sd"], p["driver"], p["target"], p["off"], p["on"]),
    )
    checks = []
    for pair in pairs[:2]:
        y = pair["target"]
        block = blocks.get(y)
        item = {k: pair[k] for k in ("target", "driver", "off", "on", "start")}
        if block is None:
            checks.append(
                item
                | {
                    "status": "unsupported",
                    "reason": "no certified two-state decay block",
                }
            )
            continue
        off = pair["off"]
        cap = fit_protection.limits(report)["events"][off][y] + fit_protection.ROUND_OFF
        try:
            evidence = _prove(
                block,
                rows[off],
                rows[pair["on"]],
                pair["driver"],
                pair["start"],
                fit["scales"][y],
                cap,
            )
        except (ArithmeticError, ValueError) as exc:
            evidence = {
                "reason": f"arithmetic or enclosure unresolved ({type(exc).__name__})"
            }
        checks.append(
            item | {"memory": block["memory"], "status": "inconclusive"} | evidence
        )
    action = "no_exclusion"
    if any(c["status"] == "control_excluded" for c in checks):
        action = "review_control"
    elif any(c["status"] == "excluded" for c in checks):
        action = "review_shared_rates"
    return {
        "protocol": PROTOCOL,
        "scope": "continuous ODE with piecewise-linear inputs on training events",
        "blocks": list(blocks.values()),
        "comparisons": checks,
        "unexamined": len(pairs) - len(checks),
        "action": action,
        "reference_sha256": content_hash([fit, train]),
    }
