"""Domain-aware optimization for public contracts with unbounded target signs."""

from __future__ import annotations

import math
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.research import candidate_fitting as fit
from autoformalism.research import (
    fit_protection,
    guarded_fit,
    interval_domain,
    response_shape,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import audit_joint_domain as dense
from scripts import forecast_domain, orion_training

POLICY = "public-signed-1"
FREE = "unspecified"


def domains(contract: dict) -> dict:
    """Missing or unknown declarations never confer permission to change sign."""
    names = contract["targets"]
    limits = contract.get("target_domains", {})
    if (
        not isinstance(limits, dict)
        or set(limits) != set(names)
        or len(limits) != len(names)
        or FREE not in limits.values()
        or not set(limits.values()) <= {FREE, "nonnegative", "positive"}
    ):
        raise ValueError("Expected explicit signed or mixed public target domains")
    return limits


def _violates(low: float, domain: str, floor: float) -> bool:
    return (
        not math.isfinite(low)
        or (domain == "positive" and low <= 0)
        or (domain == "nonnegative" and low < floor)
    )


class Engine(fit._Engine):
    """Keep all shared fitting machinery and apply each declared domain separately."""

    def _admissible(self, values: list) -> bool:
        limits = domains(self.contract)
        offsets = self.spec["evidence"].get("offsets", {})
        transfer = self.spec["evidence"].get("transfer")
        for (y, x), row in zip(values, self.rows, strict=True):
            if not np.isfinite(y).all() or not np.isfinite(x).all():
                return False
            for j, name in enumerate(self.names):
                if _violates(y[j].min(), limits[name], -1e-10):
                    return False
                if (
                    name in offsets
                    and (y[j] - row.auxiliaries[offsets[name]]).min() < -1e-10
                ):
                    return False
            if transfer and x[self.model.states.index(transfer[0])].min() < -1e-10:
                return False
        return True


def interval(contract: dict, spec: dict, params: dict, train: list, steps: int) -> dict:
    """Audit the original trace, retaining all physical and contribution witnesses."""
    limits = domains(contract)
    names = sorted(limits)
    rows = solver._rows(train, "train")
    if set(names) != set(rows[0].targets):
        raise ValueError("Wrong public channels")
    solver.replay_grid(steps)
    interval_domain.Family(spec, names)
    ev = spec.get("evidence", {})
    transfer = ev.get("transfer")
    substeps = max(2, 2 * steps // interval_domain.PARTS)
    model = solver._Rollout(spec["graph"], spec["formula"], names, substeps)
    if set(params) != set(model.parameters) or not all(
        map(math.isfinite, params.values())
    ):
        raise ValueError("Invalid replay parameters")
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            raw = interval_domain._trace(
                model,
                spec,
                params,
                rows,
                limits,
                ev.get("offsets", {}),
                transfer[0] if transfer else None,
            )
    except (ArithmeticError, RuntimeError):
        return {
            "status": "unresolved",
            "reasons": ["interval replay failed"],
            "minimum": [],
            "witnesses": [],
        }
    witnesses = [
        w
        for w in raw["witnesses"]
        if w["kind"] != "domain" or limits[w["target"]] != FREE
    ]
    return {
        "minimum": raw["minimum"],
        "witnesses": witnesses,
        "status": "failed" if witnesses else "passed",
        "reasons": sorted({f"{w['target']} interval {w['kind']}" for w in witnesses}),
        "parts": interval_domain.PARTS,
        "substeps_per_part": substeps,
    }


def audit(contract: dict, spec: dict, fit_record: dict, rows: list) -> list[str]:
    """Require interval and independent dense initial-only replay before export."""
    limits = domains(contract)
    names = sorted(limits)
    steps = fit_record["rk4_substeps"]
    p = fit_record["parameters"]
    issues = interval(contract, spec, p, rows, steps)["reasons"]
    if issues:
        return issues
    _, fine = solver.replay_grid(steps)
    parts = forecast_domain.PARTS
    rollout = solver._Rollout(
        spec["graph"], spec["formula"], names, max(2, fine // parts)
    )
    for row in solver._rows(rows, "train"):
        grid = dense._grid(row.time, parts)
        masked = row.model_copy(
            update={
                "targets": {k: (v[0],) * len(row.time) for k, v in row.targets.items()}
            }
        )
        try:
            values = dense._replay(rollout, masked, p, grid)
        except (ArithmeticError, RuntimeError, ValueError):
            return ["unresolved dense forecast"]
        if (
            values.shape != (len(names), len(grid))
            or not np.isfinite(values).all()
            or not np.all(np.diff(grid) > 0)
        ):
            return ["invalid dense forecast"]
        for name, y in zip(names, values, strict=True):
            if _violates(
                dense._minimum(grid, y)["minimum"], limits[name], dense.DOMAIN_FLOOR
            ):
                issues.append(f"{name} dense domain")
    return sorted(set(issues))


class Protected(fit_protection.ProtectedSearch):
    """Keep the constrained search except for unasserted level inequalities."""

    def evaluate(self, z, derivatives=False):
        # FeatureSearch stacks objective, per-event budgets, one level row per
        # (event, target), then all pair, feature, per-target and sign guards.
        # Keep the values and derivatives together. Avoid a fictitious low bound.
        prior = self.best
        errors, features, matrix = super().evaluate(z, derivatives)
        self.best = prior
        limits = domains(self.e.contract)
        offset = self.e.spec["evidence"].get("offsets", {})
        first = 1 + len(self.e.rows)
        keep = np.ones(len(matrix), dtype=bool)
        for i in range(len(self.floors)):
            for j, name in enumerate(self.e.names):
                if limits[name] == FREE and name not in offset:
                    keep[first + i * len(self.e.names) + j] = False
        matrix = matrix[keep]
        if matrix[1:, 0].min() >= -1e-8 and (prior is None or matrix[0, 0] < prior[0]):
            self.best = (
                float(matrix[0, 0]),
                dict(zip(self.e.keys, self.decode(z).tolist(), strict=True)),
            )
        return errors, features, matrix


def _check(e: Engine, record: dict) -> None:
    verified = e.replay(record)
    if not verified:
        raise ValueError("Checkpoint replay changed")
    record["interval"] = interval(
        e.contract, e.spec, record["parameters"], e.train, e.substeps
    )
    guarded_fit.describe(record, verified[1]["curves"])


def _polish(e: Engine, pooled: list, anchor: dict, rare: list, budget: int) -> list:
    """Recompute the protected reference on a common finer integration grid."""
    steps = 2 * max(item["steps"] for item in pooled)
    e.set_resolution(steps)
    base = e.replay({"parameters": anchor["fit"]["parameters"]})
    if not base:
        return []
    ref = fit._describe(e, *base)
    comparison = {
        "steps": steps,
        "limits": fit_protection.limits(ref),
        "point_error": fit._point_error(base[1]["curves"], anchor["points"], e.scales),
    }
    search = Protected(
        e, anchor, rare, budget, shape=response_shape.operator(e, anchor)
    )
    attempts = []
    for old in pooled:
        shot = search.run(old["parameters"])
        entry = shot | {"stage": "protected", "steps": steps, "start": old["start"]}
        attempts.append(entry)
        replay = e.replay(entry)
        if replay:
            entry["score"] = fit._score(e, replay[1]["curves"], search)
            entry["report"] = fit._describe(e, *replay)
            entry["comparison"] = comparison
            _check(e, entry)
            entry["violations"] = sorted(
                set(fit_protection.violations(ref, entry["report"])).union(
                    fit_protection.lost_responses(anchor, entry["report"]),
                    entry["interval"]["reasons"],
                )
            )
    return attempts


def _run(e: Engine, record: dict, budget: int, grids: tuple) -> dict:
    """Fit all starts, then protect landmarks and intervention contrasts."""
    reserve = budget // 3
    attempts = fit._pooled(e, budget - reserve, grids=grids)
    record["attempts"] = attempts
    pooled = [a for a in attempts if "report" in a]
    for row in pooled:
        e.set_resolution(row["steps"])
        _check(e, row)
    if not pooled:
        return fit._outcome(record, "continue_fit", ["no checkpoint passed replay"])
    anchor = min(pooled, key=fit._rank)
    settled = fit._agreement(attempts, len(e.starts))
    trials = []
    if settled and e.free.any() and any(fit._needs_protection(a) for a in pooled):
        trials = _polish(
            e, pooled, anchor["report"], record["support"]["rare_events"], reserve
        )
        attempts.extend(trials)
        settled = fit._agreement(trials, len(e.starts))
    for a in [anchor, *trials]:
        if "report" in a:
            e.set_resolution(a["steps"])
            curves = e.replay(a)[1]["curves"]
            a["report"]["point_error"] = fit._point_error(
                curves, anchor["report"]["points"], e.scales
            )
    picked = fit._choose(anchor, trials)
    settled = settled and not picked["interval"]["reasons"]
    return fit._finish(record, e, picked, settled)


def stage(
    contract: dict, spec: dict, train: list, budget: int, prior: dict | None = None
) -> dict:
    """Recreate the same constructor seed, graph, fixed coordinates and preflight."""
    contract = {"required_inputs": [], **contract}
    domains(contract)
    support = fit.analyze_support(contract, spec, train)
    result = {
        "protocol": fit.PROTOCOL,
        "domain_policy": POLICY,
        "seed": 100,
        "calls_per_start": budget,
        "input_sha256": content_hash([contract, spec, train]),
        "support": support,
        "attempts": [],
        "numerical_agreement": False,
        "nmse": None,
        "per_target": {},
        "selected": None,
        "fit": None,
        "information": None,
        "curves": [],
    }
    if support["missing_inputs"] or support["missing"]:
        return fit._outcome(result, "repair_path", ["unsupported fitted path"])
    result["structural_error"] = fit._diagnose(contract, spec, train)
    if result["structural_error"]["mean_excluded"]:
        return fit._outcome(result, "repair_structure", ["mean excluded"])
    pre = fit.common_construction.preflight(contract, spec, train)
    if pre["reasons"]:
        return fit._outcome(result, "repair_structure", pre["reasons"])
    e = Engine(contract, spec, train, support, 100)
    if not e.free.any():
        e.starts = e.starts[:1]
    grids = (2, 4, 8)
    if prior:
        if (
            prior["input_sha256"] != result["input_sha256"]
            or prior["domain_policy"] != POLICY
        ):
            raise ValueError("Changed continuation input")
        steps, warm = orion_training.joint.integrated_recovery._starts(prior)
        grids = (steps,)
        e.starts = tuple(e.vector(p) for p in warm)
    result["starts"] = [dict(zip(e.keys, x.tolist(), strict=True)) for x in e.starts]
    return _run(e, result, budget, grids)


def attempts(
    folder: Path, pin: str, c: dict, spec: dict, train: list, calls: int, recovery: bool
) -> list:
    """Checkpoint the original search and at most one independent finer retry."""
    checkpoint = orion_training.joint.storage.checkpoint
    first = checkpoint(folder, "primary", pin, partial(stage, c, spec, train, calls))
    results = [first]
    if recovery and first.get("starts") and not first["numerical_agreement"]:
        results.append(
            checkpoint(
                folder,
                "retry",
                content_hash([pin, first]),
                partial(stage, c, spec, train, min(500, calls), first),
            )
        )
    return results
