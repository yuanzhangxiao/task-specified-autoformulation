"""One preselected assessment of graph constraints, with numerical safeguards."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.orion_training import public_rows

from . import (
    aliases,
    assessment,
    causal_assess,
    certificate,
    closure,
    invariant,
    locks,
    power,
    projection,
    release,
    specification,
)

RULES = ("gaussian", "paired")
POLICY = {
    "alpha": 0.025,
    "resolution_limit": 1e-5,
    "intersection_budget": 2048,
    "certificate_work": 3_000_000,
    "reserve": 0.1,
    "review_nodes": 4096,
    "review_count": 3,
}


def implementation():
    return {
        "procedure": locks.revision(
            "adjudicate", "aliases", "certificate", "invariant", "power"
        ),
        "upstream": specification.implementation(),
        "policy": POLICY,
    }


def _local(
    rule: str,
    raw: certificate.Readings,
    design: list,
    env: causal_assess.EqualityEnvelope,
    bank: projection.Mixture,
    data: np.ndarray,
    groups: np.ndarray,
    anchor: int,
    remaining: int,
):
    """Fast screen, then independently verify every proposed exclusion."""
    alpha = POLICY["alpha"]
    report = {"local_rejection": False}
    amount = 0
    if rule == "paired":
        plan = power.prepare(design, env, bank, groups, alpha)
        p = float(power.p_values(plan, data)[0])
        report.update(plan.report() | {"local_p": p})
        if p <= alpha:
            amount = sum(len(p.left) for p in plan.pairs)
            if amount <= remaining:
                report["local_rejection"] = certificate.positive(raw, plan)
    else:
        lr = invariant.marginal(bank, groups, data)
        report.update(
            {
                "log_e_estimate": float(lr[0]),
                "contrasts": int(env.n - len(np.unique(groups))),
            }
        )
        if invariant.separated(lr, alpha)[0]:
            amount = (1 + len(raw.costs)) * env.n
            if amount <= remaining:
                certified = certificate.gaussian(raw, groups, anchor)
                # Decimal risk is 1/40, independent of binary rounding of 0.025.
                report["local_rejection"] = bool(certified * Fraction(str(alpha)) > 1)
                report["e_lower_rounded_down"] = int(1_000_000 * certified) / 1_000_000
    if amount > remaining:
        return report | {"verification": "budget_exhausted"}, 0
    return report | {
        "verification": (
            "verified"
            if report["local_rejection"]
            else "unconfirmed"
            if amount
            else "not_needed"
        )
    }, amount


def simultaneous(
    c: dict, evidence: list, issued: dict, rule: str, *, work: int, budget: int
) -> tuple[closure.Constraints, dict, dict]:
    """True-absence closure protects later disjunctions and graph queries."""
    if rule not in RULES or type(work) is not int or work < 0:
        raise ValueError("Invalid analysis or arithmetic budget")
    sd = c["independent_gaussian_sd"]
    raw = certificate.Readings.build(evidence, issued, sd)
    resolution = raw.resolution()
    if resolution > POLICY["resolution_limit"]:
        raise ArithmeticError("measurement_precision")
    design = [inputs(r) for r in evidence]
    env = causal_assess.EqualityEnvelope(design, sd)
    anchor = sorted(issued["members"]).index("constant")
    bank = projection.Mixture.bank(
        issued, sd, reserve=POLICY["reserve"] if rule == "gaussian" else 0.0
    )
    data = raw.observed / raw.sd
    atoms = closure.inventory(env)
    receipts = {}
    cache = {}
    remaining = work

    def reject(k):
        nonlocal remaining
        g = env.partition(causal_assess.closed(closure.decode(atoms, k)))
        identity = content_hash(g.tolist())
        if identity not in cache:
            result, cost = _local(
                rule, raw, design, env, bank, data, g, anchor, remaining
            )
            cache[identity] = result
            remaining -= cost
        receipts[str(k)] = identity
        return cache[identity]["local_rejection"]

    screen = invariant.traverse(atoms, reject, budget=budget)
    audit = {
        "masks": receipts,
        "partitions": cache,
        "used": work - remaining,
        "maximum_spacing_in_sd": resolution,
        "unverified": sum(
            x["verification"] in ("budget_exhausted", "unconfirmed")
            for x in cache.values()
        ),
    }
    return screen, audit, {"law": bank, "samples": data}


def evaluate(c: dict, rows: list, b: list, issued: dict, rule: str) -> dict:
    """Separate the model-conditional posterior, evidence and deployment action."""
    a, b_expected = assessment.split(rows)
    if b != b_expected or len(rows) < causal_assess.POLICY["min_events"]:
        raise ValueError("Unexpected assessment cohort")
    if rule not in RULES:
        raise ValueError("Unknown inference rule")
    info = {
        "rule": rule,
        "level": POLICY["alpha"],
        "cohort": [r["trajectory_id"] for r in b],
        "prediction_digest": content_hash(issued),
        "assumption": (
            "Independent Gaussian observations with known SD, exact starts"
            if rule == "gaussian"
            else "Joint sign symmetry on disjoint whole-pair differences, exact starts"
        ),
    }
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            screen, record, values = simultaneous(
                c,
                b,
                issued,
                rule,
                work=POLICY["certificate_work"],
                budget=POLICY["intersection_budget"],
            )
            review = specification.reflect(
                c, screen, nodes=POLICY["review_nodes"], keep=POLICY["review_count"]
            )
            report = (
                aliases.report(
                    c,
                    [inputs(r) for r in a + b],
                    issued,
                    values["law"],
                    values["samples"],
                )
                if rule == "gaussian"
                else None
            )
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        why = (
            "measurement_precision"
            if str(exc) == "measurement_precision"
            else "numeric_resolution"
        )
        return info | {
            "status": "unresolved",
            "reason": why,
            "review": None,
            "bayesian": None,
        }
    return locks.plain(
        info
        | {
            "status": "assessed",
            "closure": asdict(screen),
            "local": record,
            "bayesian": report,
            "review": review,
            "scope": "Use only closed tests for exclusions. Review graph examples.",
        }
    )


def from_fit(fit: Path, prompt: str, rows: list, rule: str) -> dict:
    """Require the original A-only model bank and frozen pre-outcome designs."""
    _, c, b, issued = specification._inputs(fit, prompt, rows)
    return evaluate(c, rows, b, issued, rule)


def run(root: Path, fit: Path, public: Path, *, rule: str = "gaussian"):
    """A separate assessment directory may never silently change its method."""
    text, data = release.packet(public)
    rows = public_rows(text, data)
    code = implementation()
    with _lock(root):
        original, c, b, issued = specification._inputs(fit, text, rows)
        pin = locks.pin(root, {"fit": original["artifact_sha256"], "rule": rule}, code)
        summary = evaluate(c, rows, b, issued, rule)
        if code != implementation():
            raise ValueError("Changed evidence implementation")
        return sealed_write(
            root / "summary.json", summary | {"plan": pin, "training_only": True}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "fit", "public"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--rule", choices=RULES, default="gaussian")
    args = cli.parse_args()
    s = run(args.root, args.fit, args.public, rule=args.rule)
    print(
        json.dumps(
            {k: s[k] for k in ("artifact_sha256", "status", "review", "bayesian")},
            indent=2,
        )
    )
