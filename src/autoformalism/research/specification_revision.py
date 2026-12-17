"""Diagnose fallible input-response clauses before looking at any fitted model.

The types refer to the entire input-to-output map, holding all other supplied
signals fixed. A differential equation driven by u(t) can have memory of u.
The classifier never receives an intended answer or a perturbation label.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import isfinite

import numpy as np

from autoformalism.research import common_input_revision as routes
from autoformalism.research.trajectory_function_fitting import _rows

NONE = "independent"
NOW = "current_only"
PAST = "history_matters"
ALL = (NONE, NOW, PAST)
SHARED = {
    "common_hidden_preparation",
    "observed_initial",
    "shared_causal_initialization",
}


@dataclass(frozen=True)
class Clause:
    """Each alternative is one reading and admits a set of possible behaviors."""

    driver: str
    readings: tuple[tuple[str, ...], ...]

    def __post_init__(self):
        if (
            not isinstance(self.driver, str)
            or not self.driver.strip()
            or not isinstance(self.readings, tuple)
            or not self.readings
            or any(
                not isinstance(r, tuple)
                or not r
                or any(h not in ALL for h in r)
                or len(set(r)) != len(r)
                for r in self.readings
            )
        ):
            raise ValueError("Unknown or empty response reading")
        if len({frozenset(r) for r in self.readings}) != len(self.readings):
            raise ValueError("Duplicate interpretations")


def variants(driver: str) -> dict[str, Clause]:
    """Systematically vary one effective-use obligation at the prediction boundary."""
    return {
        "reference": Clause(driver, ((NOW, PAST),)),
        "incomplete": Clause(driver, (ALL,)),
        "incorrect": Clause(driver, ((NONE,),)),
        "over_restrictive": Clause(driver, ((NOW,),)),
        "ambiguous": Clause(driver, ((NOW,), (PAST,))),
    }


def _exceeds(a: float, b: float, error: float) -> bool:
    """Strictly disjoint intervals on the supplied finite binary numbers."""
    return abs(Fraction(a) - Fraction(b)) > 2 * Fraction(error)


def _prefix_conflict(events, errors):
    """If all forcing prefixes match, a discrepancy challenges the common setup."""
    for a, b in combinations(events, 2):
        if a.time != b.time or a.covariates != b.covariates:
            continue
        left, right = a.inputs | a.auxiliaries, b.inputs | b.auxiliaries
        if any(a.targets[n][0] != b.targets[n][0] for n in a.targets):
            continue
        stop = len(a.time)
        for n in left:
            diff = np.flatnonzero(np.not_equal(left[n], right[n]))
            if len(diff):
                stop = min(stop, int(diff[0]))
        for n, e in errors.items():
            if stop:
                i = int(
                    np.argmax(
                        np.abs(np.subtract(a.targets[n][:stop], b.targets[n][:stop]))
                    )
                )
                if _exceeds(a.targets[n][i], b.targets[n][i], e):
                    return {
                        "events": [a.trajectory_id, b.trajectory_id],
                        "time": a.time[i],
                        "target": n,
                    }
    return None


def screen(rows: list[dict], *, initialization: str, errors: dict[str, float]) -> dict:
    """Find paired lower bounds. Never infer agreement from a lack of witnesses.

    Inputs and other channels are exact supplied paths between shared knots.
    errors is an allowed absolute residual per target, including any measurement
    allowance. The initial observations and all other declared initial data must
    be equal. No trajectory-specific fitted initials or hidden switches.
    """
    events = sorted(_rows(rows, "train"), key=lambda x: x.trajectory_id)
    if set(errors) != set(events[0].targets) or any(
        isinstance(e, bool) or not isfinite(e) or e < 0 for e in errors.values()
    ):
        raise ValueError("Expected a finite nonnegative tolerance for every target")
    by_id = {r.trajectory_id: r for r in events}
    conflict = _prefix_conflict(events, errors)
    evidence = {}
    for driver in sorted(events[0].inputs):
        pairs = routes.schedule_pairs(rows, driver)
        proofs = {}
        observations = {}
        for pair in pairs:
            a, b = by_id[pair["off"]], by_id[pair["on"]]
            changed = np.not_equal(a.inputs[driver], b.inputs[driver])
            started = np.maximum.accumulate(changed)
            # The other external schedules match throughout. Require exact
            # equality of every auxiliary through the proposed witness.
            clean = np.ones(len(started), dtype=bool)
            for n in pair["changed_auxiliaries"]:
                clean &= np.minimum.accumulate(
                    np.equal(a.auxiliaries[n], b.auxiliaries[n])
                )
            for n, err in sorted(errors.items()):
                av, bv = a.targets[n], b.targets[n]
                delta = np.subtract(bv, av)
                if not np.all(np.isfinite(delta)):
                    raise ValueError("Unrepresentable target contrast")
                for hypothesis, eligible in [
                    (NONE, started),
                    (NOW, started & ~changed),
                ]:
                    for dest, mask in [
                        (observations, eligible),
                        (proofs, eligible & clean),
                    ]:
                        if dest is proofs and (
                            initialization not in SHARED or conflict
                        ):
                            continue
                        indices = np.flatnonzero(mask)
                        if not len(indices):
                            continue
                        i = int(indices[np.argmax(np.abs(delta[indices]))])
                        if not _exceeds(av[i], bv[i], err):
                            continue
                        row = {
                            "events": [a.trajectory_id, b.trajectory_id],
                            "target": n,
                            "time": a.time[i],
                            "first_changed_knot": a.time[pair["start"]],
                            "driver_values": [a.inputs[driver][i], b.inputs[driver][i]],
                            "observations": [av[i], bv[i]],
                            "difference": float(delta[i]),
                            "error_bound": abs(float(delta[i])) / 2,
                            "tolerance": err,
                            "other_changes": [
                                k
                                for k in pair["changed_auxiliaries"]
                                if a.auxiliaries[k][: i + 1]
                                != b.auxiliaries[k][: i + 1]
                            ],
                        }
                        table = dest.setdefault(hypothesis, {})
                        if (
                            n not in table
                            or table[n]["error_bound"] < row["error_bound"]
                        ):
                            table[n] = row
        evidence[driver] = {
            "driver": driver,
            "initialization": initialization,
            "conflict": conflict,
            "pairs": len(pairs),
            "events": len({p[key] for p in pairs for key in ("off", "on")}),
            "isolated_pairs": sum(not p["changed_auxiliaries"] for p in pairs),
            "excluded": proofs,
            "contrasts": observations,
        }
    return evidence


def decide(clause: Clause, evidence: dict) -> dict:
    """Intersect every reading with the surviving classes. Keep all alternatives.

    Removing a rejected restriction gives the weakest admissible relaxation.
    The witness may independently require a response or dependence on history.
    Numerical model failures never enter this elimination step.
    """
    if evidence["driver"] != clause.driver:
        raise ValueError("Evidence for another input")
    blocked = (
        evidence["initialization"] not in SHARED or evidence["conflict"] is not None
    )
    excluded = set(evidence["excluded"])
    if excluded not in (set(), {NONE}, {NONE, NOW}) or (blocked and excluded):
        raise ValueError("Inconsistent exclusion record")
    remaining = [h for h in ALL if h not in excluded]
    readings = [list(r) for r in clause.readings]
    compatible = [[h for h in r if h in remaining] for r in readings]
    options = [r for r in compatible if r]
    if blocked:
        action = "review_preparation_or_data"
    elif not options:
        action = "propose_relaxation"
    elif len(options) == 1 and len(readings) > 1:
        action = "resolve_ambiguity"
    elif len(readings) > 1:
        action = "retain_alternatives"
    elif excluded and NONE in readings[0]:
        action = "propose_missing_response"
    else:
        action = "preserve"
    if blocked:
        judgement = "unresolved"
    elif not options:
        judgement = "contradicted"
    elif len(options) == 1 and len(readings) > 1:
        judgement = "one_reading_survives"
    elif len(options) < len(readings):
        judgement = "some_readings_excluded"
    elif excluded and len(readings) == 1 and NONE in readings[0]:
        judgement = "omission_identified"
    elif excluded and set(remaining) <= set(readings[0]) and len(readings) == 1:
        judgement = "required_effect_supported"
    else:
        judgement = "unresolved"
    return {
        "driver": clause.driver,
        "readings": readings,
        "surviving_readings": options,
        "action": action,
        "judgement": judgement,
        "confidence": "conditional_deduction"
        if judgement != "unresolved"
        else "unresolved",
        "proposal": options if options else [remaining],
        "required_responses": sorted(evidence["excluded"].get(NONE, {})),
        "required_history": sorted(evidence["excluded"].get(NOW, {})),
    }


def numerical_advice(evidence: dict, branches: dict[str, dict]) -> dict:
    """Collect guarded fits without turning any finite model search into a proof.

    Each entry corresponds to one upstream model and one input. Keep all
    successes as well as fits that already explain the contrast without the
    edit. Multiple fits may reuse the very same observations.
    """
    supported, unchanged = [], []
    for key, branch in sorted(branches.items()):
        finding = branch["finding"]
        if finding["driver"] != evidence["driver"]:
            raise ValueError("Numerical evidence for another driver")
        if finding["reason"] == "missing route but contrast already explained":
            unchanged.append(key)
        for form, trial in sorted(branch["attempts"].items()):
            if trial["fit"]["status"] == "fitted" and not trial["audit"]["reasons"]:
                supported.append(
                    {"parent": key, "form": form, "target": finding["target"]}
                )
    review = evidence["initialization"] not in SHARED or evidence["conflict"]
    return {
        "confidence": "numerical_support" if supported and not review else "unresolved",
        "action": (
            "review_preparation_or_data"
            if review
            else "compare_alternatives"
            if supported and unchanged
            else "investigate_response"
            if supported
            else "no_numerical_amendment"
        ),
        "parents_screened": len(branches),
        "passing_edits": supported,
        "already_explained": unchanged,
    }


def audit_predictions(evidence: dict, curves: list[dict]) -> list[dict]:
    """Turn conditional deductions into necessary checks for a fitted alternative.

    A missed contrast is a counterexample for this vector and error budget.
    It does not refute the graph, the specification or the equation family.
    """
    by_id = {r["trajectory_id"]: r for r in curves}
    if len(by_id) != len(curves) or any(not n.startswith("train_") for n in by_id):
        raise ValueError("Expected unique training forecasts")
    checks = []
    for h, targets in sorted(evidence["excluded"].items()):
        for target, w in sorted(targets.items()):
            a, b = (by_id[n] for n in w["events"])
            if a["time"] != b["time"]:
                raise ValueError("Mismatched forecast grids")
            i = a["time"].index(w["time"])
            if [r["observed"][target][i] for r in (a, b)] != w["observations"]:
                raise ValueError("Witness changed since screening")
            p, q = (Fraction(r["predicted"][target][i]) for r in (a, b))
            u, v = map(Fraction, w["observations"])
            gap = abs((q - p) - (v - u))
            checks.append(
                {
                    "excluded": h,
                    "driver": evidence["driver"],
                    "target": target,
                    "events": w["events"],
                    "time": w["time"],
                    "observed": float(v - u),
                    "predicted": float(q - p),
                    "same_direction": (q - p) * (v - u) > 0,
                    "error_bound": float(gap / 2),
                    "tolerance": w["tolerance"],
                    "within_contrast_tolerance": gap <= 2 * Fraction(w["tolerance"]),
                }
            )
    return checks
