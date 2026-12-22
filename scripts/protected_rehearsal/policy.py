"""Local complexity, protection and escalation rules on top of the coupled solver."""

from __future__ import annotations

import ast
import math

from autoformalism.research.fit_protection import ROUND_OFF
from scripts.coupled_revision import operators, review

from . import shapes

ABS = 1e-4
REL = 0.05


def _ops(term: dict) -> int:
    """Count public mathematical operators, independently of library implementation."""
    operators.checked(term["operation"], term["template"], tuple(term["settings"]))
    return sum(
        isinstance(node, (ast.Call, ast.BinOp, ast.UnaryOp))
        for k in ("operation", "template")
        for node in ast.walk(ast.parse(term[k], mode="eval"))
    )


def cost(option: dict) -> tuple[int, int, int, int]:
    """Count additions relative to the original model. Shared time scales count once."""
    terms = option["model"]["terms"]
    route = option.get("route")
    modes = {
        None: (0, 0, 0, 0),
        "direct": (0, 1, 1, 1),
        "lag": (1, 2, 1, 3),
        "difference": (1, 3, 1, 4),
        "both": (1, 3, 2, 5),
    }
    states, edges, added, ops = modes[route["kind"] if route else None]
    return states, edges, len(terms) + added, sum(map(_ops, terms)) + ops


def error(choice: dict) -> float:
    value = choice["review"]["report"]["nmse"]
    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid objective")
    return value


def simplest(options: list[dict]) -> dict:
    """Use a single band about the minimum over all admitted alternatives."""
    best = min(map(error, options))
    limit = best + max(ABS, REL * best)
    return min(
        (x for x in options if error(x) <= limit), key=lambda x: (cost(x), error(x))
    )


def missing(report: dict, rows: list[dict], targets: list[str]) -> dict | None:
    """Prioritize a failed informative rare contrast, then the largest scaled RMSE."""
    events = {r["trajectory_id"]: i for i, r in enumerate(rows)}
    drivers = list(rows[0]["inputs"])

    def order(p):
        return (
            not p["mandatory"],
            -p["error_sd"],
            drivers.index(p["driver"]),
            targets.index(p["target"]),
            events[p["off"]],
            events[p["on"]],
        )

    return min(
        (
            p
            for p in report["contrasts"]["pairs"]
            if p["informative"] and not p["adequate"]
        ),
        key=order,
        default=None,
    )


def match(report: dict, focus: dict) -> dict:
    """Require the measured interval and event identities to remain fixed."""
    keys = ("driver", "target", "on", "off", "start", "peak_time", "observed", "rms")
    (item,) = (
        r for r in report["contrasts"]["pairs"] if all(r[k] == focus[k] for k in keys)
    )
    return item


def guard(
    check: dict, references: list[dict], *, focus: dict | None = None
) -> list[str]:
    """Check a full candidate against the parent and all committed checkpoints."""
    if not references:
        raise ValueError("An incumbent is required")
    issues = set(check["problems"])
    if "report" not in check:
        return sorted(issues or {"no_report"})
    report = check["report"]
    for old in references:
        before = old["review"]["report"]
        issues.update(review.lost(before, report))
        issues.update(shapes.lost(before, report))
    ref = references[-1]["review"]
    if focus is None:
        issues.update(review.compare(check, references[0]["review"], ref))
    else:
        if match(ref["report"], focus)["adequate"] or not focus["informative"]:
            raise ValueError("No residual intervention failure to repair")
        if not match(report, focus)["adequate"]:
            issues.add("missed_response")
        if not check.get("coarse_adequate"):
            issues.add("coarse_response")
        for start, trial in (
            (ref["report"]["nmse"], report["nmse"]),
            (ref["check_nmse"], check["check_nmse"]),
        ):
            if trial > start + min(ABS, REL * start) + ROUND_OFF:
                issues.add("rescue_loss")
    return sorted(issues)
