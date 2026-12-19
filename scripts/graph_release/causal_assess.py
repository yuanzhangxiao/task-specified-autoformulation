"""Predictive model odds and open-family tests of possible input paths.

One density from A-fitted equations scores all of B. The null bound pools
only those output samples forced to agree, even in an unseen equation family.
"""

from __future__ import annotations

from copy import deepcopy
from math import log, log1p
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash

from . import (
    assessment,
    bayes,
    budget,
    contrasts,
    flow,
    flow_revision,
    flow_search,
    flow_solve,
    flow_terms,
    locks,
)
from .topology import Fact

POLICY = {
    "alpha": 0.025,
    "min_events": 4,
    "max_primary": 6,
    "max_rival": 8,
    "log_price": 0.5 * log(2.0),
    "outside": 0.1,
    "version": "predictive-2",
}


def _values(outputs: list, sd: dict) -> np.ndarray:
    return np.concatenate(
        [np.asarray(row[y][1:], float) / sd[y] for y in sorted(sd) for row in outputs]
    )


class EqualityEnvelope:
    """Arbitrary means under the equalities implied by missing transmissions."""

    def __init__(self, events: list[dict], sd: dict):
        # Erase assessment values beyond initial time before building contrasts.
        design = [
            {
                "trajectory_id": f"train_design_{i:06}",
                "targets": {
                    y: [v] * len(event["time"]) for y, v in event["initial"].items()
                },
                **{
                    k: event[k] for k in ("time", "inputs", "covariates", "auxiliaries")
                },
            }
            for i, event in enumerate(events)
        ]
        self.sd = sd
        sizes = np.array([len(e["time"]) - 1 for e in design])
        offsets = np.cumsum(np.r_[0, sizes[:-1]])
        width = int(sizes.sum())
        positions = {y: i * width + offsets for i, y in enumerate(sorted(sd))}
        self.n = width * len(sd)
        self.groups = []
        for group in contrasts.design(design):
            index = np.array(group.indices) - 1
            self.groups.append(
                (
                    group.clause,
                    index + positions[group.target][group.left],
                    index + positions[group.target][group.right],
                )
            )

    def partition(self, forbidden: frozenset[Fact]) -> np.ndarray:
        """Union all mandated equalities and close transitively. No double counting."""
        parent = np.arange(self.n)

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for clause, left, right in self.groups:
            if clause <= forbidden:
                for i, j in zip(left, right, strict=True):
                    parent[root(j)] = root(i)
        return np.array([root(i) for i in range(self.n)])

    def upper(self, forbidden: frozenset[Fact], data: np.ndarray) -> dict:
        groups = self.partition(forbidden)
        cap = budget.partition_upper(data, groups)
        return {"log_upper": cap, "equalities": self.n - len(np.unique(groups))}


def closed(bans) -> frozenset[Fact]:
    """A path prohibition also excludes filtering, but permits an initial map."""
    out = set(bans)
    for f in bans:
        if f.kind == "path":
            out.add(Fact(f.source, f.target, "memory"))
        if f.kind in ("path", "memory"):
            out.add(Fact(f.source, f.target, "delayed_path"))
    return frozenset(out)


def _weaken(c: dict) -> dict:
    # Keep the candidate permissions, targets, starts and observation law. A
    # shadow model can violate a pathway statement, never a deployment export.
    return c | {"required": [], "excluded": []}


def _shortlist(root: Path, c: dict, fitting: list) -> list:
    """Fit on A without imposing the claims being assessed."""
    identity = content_hash([c, fitting, flow.implementation(), POLICY])
    result = locks.stage(
        root,
        "free",
        identity,
        lambda: flow._run(root / "training", identity, _weaken(c), fitting),
    )
    available = []
    for i, receipt in enumerate(result.get("receipts", [])):
        t = sealed_read(root / "training" / f"fit-{i:02}.json")["value"]
        if content_hash(t) != receipt:
            raise ValueError("Changed scientific comparison receipt")
        if t["audit"].get("active"):
            available.append(t)
    return [
        t["model"]
        for t in sorted(
            available, key=lambda t: (t["audit"]["mean"], t["model"]["cost"])
        )[: POLICY["max_primary"]]
    ]


def _simplify(m: dict, source: str, collapse: bool) -> dict | None:
    """Delete a driver's links or replace its delays by immediate responses."""
    eqs = deepcopy(m["equations"])
    changed = False
    cost = 0
    for eq in eqs:
        chosen = []
        used = set()
        price = 0
        for term in eq["terms"]:
            a = flow_terms.Atom.parse(term["atom"])
            if source in a.names:
                if not collapse:
                    changed = True
                    continue
                if a.depth:
                    changed = True
                    a = flow_terms.Atom(a.transform, a.names, "identity", a.modulated)
                    term["seed"] = term["seed"][1:]
                    term["atom"] = a.key()
            if a not in used:
                price += a.price + a.depth
                chosen.append(term)
                used.add(a)
        cost += price
        eq.update(terms=chosen, cost=price)
    if not cost or not changed:
        return None
    return {k: m[k] for k in ("rule", "settings", "contract")} | {
        "equations": eqs,
        "cost": cost,
    }


def _rival(model, data, records):
    try:
        fit = flow._refine(model, data, records)
        if fit["audit"].get("active"):
            return {"fit": fit["model"]}
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        pass
    return {"fit": None}


def train_bank(root: Path, c: dict, fitting: list) -> dict:
    """Freeze all trained rivals before any assessment targets are consumed."""
    terms = _shortlist(root, c, fitting)
    trained = {flow_revision.signature(m): m for m in terms}
    if terms:
        data, records = flow_solve.prepare(c, terms[0]["settings"], fitting)
        sources = sorted(
            {
                x
                for m in terms
                for eq in m["equations"]
                for t in eq["terms"]
                for x in t["atom"][1]
                if x != eq["output"]
            }
        )
        seen = set(trained)
        candidates = []
        for m in terms:
            for u in sources:
                for collapse in [False, True]:
                    candidate = _simplify(m, u, collapse)
                    if candidate:
                        identity = flow_revision.signature(candidate)
                        if identity not in seen:
                            candidates.append(candidate)
                            seen.add(identity)
        for i, m in enumerate(candidates[: POLICY["max_rival"]]):
            t = locks.stage(
                root,
                f"rival-{i}",
                content_hash([m, fitting]),
                lambda m=m: _rival(m, data, records),
            )
            if t["fit"] is not None:
                trained[flow_revision.signature(m)] = t["fit"]
    return {
        "fit_ids": [r["trajectory_id"] for r in fitting],
        "fitted": trained,
        "primary_count": len(terms),
    }


def issue(bank: dict, design: list[dict], c: dict) -> dict:
    """Conditional on design, mix absolute forecasts, never observed differences."""
    sd = c["independent_gaussian_sd"]
    flat = [{y: [v] * len(e["time"]) for y, v in e["initial"].items()} for e in design]
    roster = {
        "constant": {
            "prediction": flat,
            "cost": 0,
            "support": [Fact(y, y, "initial") for y in sd],
        }
    }
    numerical = []
    for name, m in sorted(bank["fitted"].items()):
        try:
            pred = flow_solve.predict(m, design)
            graph = flow_search.graph(m["equations"])
            roster[name] = {
                "prediction": pred,
                "cost": m["cost"],
                "support": sorted(graph.support(frozenset(sd))),
            }
        except (ValueError, ArithmeticError, RuntimeError):
            numerical.append(name)
    return {"members": roster, "failed_before_scoring": numerical}


def _statements(c: dict) -> dict:
    claims = {}
    for y in c["targets"]:
        for key, item in assessment._claims(c, y).items():
            if key != "joint":
                claims[f"{y}/{key}"] = item
    if claims:
        claims["joint"] = bayes.Claim(
            tuple(frozenset(Fact(*t) for t in clause) for clause in c["required"]),
            frozenset(Fact(*t) for t in c["excluded"]),
        )
    return claims


def _open(claim, envelope, data, log_q):
    """Simultaneous confidence against all graphs respecting a missing link."""
    tests = {}
    # Rejection here would challenge a stated prohibition, even if additional
    # states, equations and competing parameters had gone unexplored.
    checks = [("forbidden", claim.forbidden)] if claim.forbidden else []
    # Negating one disjunction requires every member to be absent.
    checks.extend((f"missing_any_of_{i + 1}", g) for i, g in enumerate(claim.required))
    for tag, absent in checks:
        item = envelope.upper(closed(absent), data)
        ratio = float(log_q - item["log_upper"])
        tests[tag] = item | {
            "absent": sorted(absent),
            "log_e": ratio,
            "excluded": ratio > -log(POLICY["alpha"]) + 1.0e-10,
        }
    return tests


def probabilities(c: dict, b: list, issued: dict) -> dict:
    sd = c["independent_gaussian_sd"]
    envelope = EqualityEnvelope([inputs(r) for r in b], sd)
    obs = _values([r["targets"] for r in b], sd)
    roster = issued["members"]
    headers = sorted(roster)
    predictions = np.vstack([_values(roster[k]["prediction"], sd) for k in headers])
    if not np.isfinite(predictions).all():
        raise ArithmeticError("Invalid assessment predictions")
    logs = -0.5 * np.sum((predictions - obs) ** 2, axis=1)
    names = [frozenset(Fact(*f) for f in roster[k]["support"]) for k in headers]
    prior = bayes.normalize(
        np.array([-POLICY["log_price"] * roster[k]["cost"] for k in headers])
    )
    reserve = POLICY["outside"]
    delta = obs - _values(roster["constant"]["prediction"], sd)
    lengths = [len(r["time"]) - 1 for r in b] * len(sd)
    outside = assessment._outside(delta, np.cumsum(np.r_[0, lengths[:-1]]))
    fixed = bayes.assess(
        prior,
        logs,
        logs,
        alpha=POLICY["alpha"],
        outside=np.array(outside),
        reserve=reserve,
    )
    outside_mass = float(
        expit(log(reserve) - log1p(-reserve) + outside - logsumexp(prior + logs))
    )
    statements = {}
    for key, claim in _statements(c).items():
        truth = np.array([claim.holds(s) for s in names], bool)
        result = fixed.statement(truth)
        both = result["both_sides"]
        p = min(1.0, float(result["posterior"]))
        intervals = [
            (1 - outside_mass) * p,
            min(1.0, (1 - outside_mass) * p + outside_mass),
        ]
        tests = _open(claim, envelope, obs, fixed.log_q)
        if tests.get("forbidden", {}).get("excluded", False):
            conclusion = "prohibition_contradicted"
        elif (
            not claim.forbidden
            and claim.required
            and all(t["excluded"] for t in tests.values())
        ):
            conclusion = "required_disjunctions_supported"
        else:
            conclusion = "unresolved"
        statements[key] = {
            "prior_named": float(result["prior"]) if both else None,
            "posterior_named": p if both else None,
            "log_bayes_factor": float(result["log_bayes_factor"]) if both else None,
            "unknown_outside_label": intervals if both else None,
            "both_sides": both,
            "compatible_fitted": int(truth.sum()),
            "open_family_tests": tests,
            "scientific_disposition": conclusion,
        }
    return {
        "targets": sorted(sd),
        "statements": statements,
        "observations": len(obs),
        "prior_outside": reserve,
        "posterior_outside": outside_mass,
        "log_predictive": float(fixed.log_q),
        "all_point_predictions_excluded": bool(np.all(fixed.removed)),
        "named": {
            k: {
                "prior": float(np.exp(prior[i])),
                "log_likelihood": float(logs[i]),
                "posterior": float(np.exp(fixed.log_mass[i])),
                "point_excluded": bool(fixed.removed[i]),
            }
            for i, k in enumerate(headers)
        },
    }


def implementation():
    return {
        "code": locks.revision("causal_assess", "budget"),
        "predictor": flow.implementation(),
        "policy": POLICY,
    }


def audit(root: Path, c: dict, rows: list) -> dict:
    """Use one fixed split. Repeated trials on the same data are not replications."""
    if not c["independent_gaussian_sd"]:
        return {"status": "no_declared_noise_law"}
    if len(rows) < POLICY["min_events"]:
        return {"status": "too_few_training_events"}
    a, b = assessment.split(rows)
    with _lock(root):
        code = implementation()
        identity = locks.pin(
            root, {"specification": content_hash(c), "data": content_hash(rows)}, code
        )
        training = locks.stage(
            root, "bank", content_hash([c, a, code]), lambda: train_bank(root, c, a)
        )
        if set(training["fit_ids"]) & {r["trajectory_id"] for r in b}:
            raise ValueError("Evidence reused")
        signals = [inputs(r) for r in b]
        frozen = locks.stage(
            root,
            "issued",
            content_hash([training, signals]),
            lambda: issue(training, signals, c),
        )
        summary = probabilities(c, b, frozen)
        if code != implementation():
            raise ValueError("Changed assessment code")
        return sealed_write(
            root / "summary.json",
            locks.plain(
                summary
                | {
                    "status": "conditional_point_mixture",
                    "training_only": True,
                    "plan": identity,
                    "fit_ids": training["fit_ids"],
                    "assessment_ids": [r["trajectory_id"] for r in b],
                    "forecast_receipt": content_hash(frozen),
                    "failed_before_scoring": frozen["failed_before_scoring"],
                    "policy": POLICY,
                }
            ),
        )
