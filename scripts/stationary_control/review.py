"""Audit training-only endpoints, separating fit, return, and process evidence."""

from __future__ import annotations

from statistics import median

import numpy as np

from scripts import controlled_recovery
from scripts.feedback_paths import integrate
from scripts.graph_release.locks import plain
from scripts.process_evidence import coordinates, determine, loss, optimize, study

from . import control, fitting


def restriction(
    case: study.Case, observed: dict, option: dict
) -> tuple[control.Stationary | None, str]:
    """Use only the input design and measured controls to establish applicability."""
    spec = coordinates.Link.restore(case.brief, option["readout"])
    summary = observed["targets"][spec.target]
    if summary["status"] != "common_level":
        return None, summary["status"]
    level = summary["levels"][0] / float(case.data.mesh.unit[0])
    try:
        rule = control.Stationary(spec, level, case.data.mesh.domains[0])
    except ValueError as exc:
        return None, str(exc)
    return rule, "eligible"


def _check(
    case: study.Case, record: dict, pairs: list[dict], rule: control.Stationary | None
) -> None:
    """Verify the native trials, work, and within-slot choice, including failures."""
    diag = record["diagnostic"]
    work = diag["work"]["whole"]
    trials = diag["trials"]
    if (
        diag["budget"] != loss.LIMIT
        or not 1 <= diag["calls"] <= loss.LIMIT
        or diag["calls"] != work["calls"]
        or work["cap"] != loss.LIMIT
        or len(trials) > 2
        or len(trials) > work["feasible"]
        or diag["audit_integrations"]
        != 2 * (len(trials) + sum(not t["issues"] for t in trials))
        or record["result"] != fitting.choose(trials)
    ):
        raise ValueError("Changed fitting allowance or result")
    option = record["option"]
    if rule is not None:
        start = rule.expand(rule.reduce(option["initial"]))[0]
        if not np.array_equal(start, record["projected"]):
            raise ValueError("Wrong projected start")
    for trial in trials:
        p = np.asarray(trial["theta"])
        if rule is not None:
            values = rule.spec.check(p)
            x = rule.level
            expected = (
                values["return"] * rule.spec.terms(x)[0]
                + values.get("third", 0.0) * x**3
            )
            if p[0] != expected:
                raise ValueError("Violated equilibrium constraint")
        again = fitting.audit(case.brief, case.data, option, pairs, p)
        if plain(again) != trial:
            raise ValueError("Native replay changed")


def _gap(
    case: study.Case,
    spec: coordinates.Link,
    theta: np.ndarray,
    observed: dict,
    curves: list[dict],
) -> dict:
    """Measure stationary displacement and actual drift, retaining missing roots."""
    info = observed["targets"][spec.target]
    name = case.brief.keys[spec.target]
    unit = float(case.data.mesh.unit[0])
    sd = case.data.info["sd"][name]
    y = control.root(spec, theta, case.data.mesh.domains[0])
    level = info["levels"][0] if info["status"] == "common_level" else None
    equilibrium = None if y is None else y * unit
    gap = None if equilibrium is None or level is None else equilibrium - level
    return {
        "observed": level,
        "root": equilibrium,
        "sd": sd,
        "gap": gap,
        "gap_sd": None if gap is None else gap / sd,
        "rate_at_level": None
        if level is None
        else float(spec.rate(level / unit, spec.check(theta))),
        "max_drift_sd": max(
            (
                float(
                    np.max(abs(np.asarray(curves[i][name]) - curves[i][name][0])) / sd
                )
                for i in info["stationary"]
            ),
            default=None,
        ),
    }


def assess(
    case: study.Case,
    observed: dict,
    label: str,
    record: dict,
    pairs: list[dict],
    rule: control.Stationary | None,
) -> dict:
    """Record original absolute and control-subtracted evidence on the same rows."""
    _check(case, record, pairs, rule)
    result, diag = record["result"], record["diagnostic"]
    option = record["option"]
    spec = coordinates.Link.restore(case.brief, option["readout"])
    out = {
        "issues": result["issues"],
        "calls": diag["calls"],
        "audit_integrations": diag["audit_integrations"],
        "termination": diag["work"]["whole"]["termination"],
    }
    if result["issues"]:
        return out
    p = np.array(result["theta"])
    b, data, rows = case.brief, case.data, case.rows
    states = optimize.trajectory(b, data, option, p)
    curves = data.mesh.outputs(
        states, [integrate.inputs(r) for r in rows], b.task.names("targets")
    )
    # Independent recomputation from the public raw levels, without t=0 in errors.
    name = b.keys[spec.target]
    actual = [np.asarray(r["targets"][name]) for r in rows]
    variance = np.var(np.concatenate(actual))
    errors = [
        float(np.mean((y[1:] - np.asarray(v[name][1:])) ** 2) / variance)
        for y, v in zip(actual, curves, strict=True)
    ]
    if not np.allclose(errors, result["per_event"], rtol=1e-10, atol=1e-13):
        raise ValueError("Raw event errors disagree")
    views = controlled_recovery.assess(b, rows, curves, spec.source, spec.target)
    grades = determine.evaluate(b, data, rows, record, label, case.bound)
    return out | {
        "nmse": result["loss"],
        "objective": result["objective"],
        "landmark": result["landmark"],
        "per_event": errors,
        "interior_equilibrium": result["interior_equilibrium"],
        "equilibrium": _gap(case, spec, p, observed, curves),
        "recovery": views,
        "checks": {
            k: {
                "grade": v.grade("protected"),
                "claims": [
                    {
                        name: g[name]
                        for name in (
                            "source",
                            "target",
                            "kind",
                            "status",
                            "veto",
                            "prior_absolute",
                            "internal",
                        )
                        if name in g
                    }
                    for g in v.findings
                ],
            }
            for k, v in grades.items()
        },
    }


def compact(arm: dict | None) -> dict | None:
    """Denominators refer to jointly supported pairs, never to a pool of slots."""
    if arm is None or arm["issues"]:
        return arm
    r = arm["recovery"]
    return {
        **{
            k: arm[k]
            for k in (
                "issues",
                "calls",
                "audit_integrations",
                "termination",
                "nmse",
                "objective",
                "landmark",
                "equilibrium",
            )
        },
        "recovery": r["status"],
        "pairs": r["counts"]["pairs"],
        "supported": r["counts"]["supported"],
        "joint": r["counts"]["consistent"],
        **{k: v["reproduced"] for k, v in r["views"].items()},
        **{k: v["grade"] for k, v in arm["checks"].items()},
    }


def summarize(records: dict) -> dict:
    """Report complete-case changes alongside every failure, never promote a model."""
    table = {}
    for slot, row in records.items():
        free, fixed = (compact(row[k]) for k in ("free", "fixed"))
        delta = None
        if fixed is not None and not fixed["issues"] and not free["issues"]:
            delta = fixed["nmse"] - free["nmse"]
        table[slot] = row["design"] | {"free": free, "fixed": fixed, "delta": delta}
    groups = {}
    for objective in sorted({v["objective"] for v in table.values()}):
        slots = {k: v for k, v in table.items() if v["objective"] == objective}
        diffs = [v["delta"] for v in slots.values() if v["delta"] is not None]
        g = {
            "slots": len(slots),
            "paired": len(diffs),
            "lower": sum(d < -1e-12 for d in diffs),
            "higher": sum(d > 1e-12 for d in diffs),
            "tied": sum(abs(d) <= 1e-12 for d in diffs),
            "median_delta": median(diffs) if diffs else None,
        }
        for key in ("free", "fixed"):
            fitted = {k: v[key] for k, v in slots.items() if v[key] is not None}
            valid = {k: v for k, v in fitted.items() if not v["issues"]}
            best = min(valid, key=lambda k: (valid[k]["nmse"], k), default=None)
            g[key] = {
                "attempted": len(fitted),
                "qualified": len(valid),
                "calls": sum(v["calls"] for v in fitted.values()),
                "audit_integrations": sum(
                    v["audit_integrations"] for v in fitted.values()
                ),
                "best_nmse_slot": best,
                "median_nmse": median(v["nmse"] for v in valid.values())
                if valid
                else None,
                "consistent": sum(
                    v["recovery"] == "consistent" for v in valid.values()
                ),
            }
        groups[objective] = g
    return {"table": table, "by_objective": groups}
