"""A failed matched response opens a bounded refit, then a finite graph search."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from autoformalism.research.integrated_forecast import inputs
from scripts import orion_response_fit
from scripts.coupled_revision import numeric, placement, system, trial

from . import nominate, policy, search, shapes, wiring


def _span(team, i: int, x: float) -> float:
    """Allow up to a sixteenfold move while staying inside both old sign bounds."""
    if x == 0 or i >= len(team.law.point):
        return 0.0
    a, b = sorted((team.low[i] / x, team.high[i] / x))
    upper = min(16.0, 1.0 / a if a > 0 else math.inf, b)
    return math.log(max(1.0, upper))


class Transform:
    """Expose the Jacobian in solver coordinates, including a signed log-scale refit."""

    def __init__(self, study, grid, anchor, ranked, offer=None, wide=False):
        original = anchor["model"]
        team = study.team
        n = len(team.law.point)
        m = original
        coords = []
        self.route = None
        if offer:
            self.route = offer["route"]
            team = wiring.extend(
                team, [inputs(r) for r in study.rows], self.route, offer["start"]
            )
            m = wiring.convert(
                study.team.law, original, self.route["kind"], offer["start"]
            )
            coords = list(range(n, len(team.law.point)))
        add = len(coords)
        coords.extend(
            [j if j < n else j + add for j in ranked[: placement.BLOCK + 1 - add]]
        )
        self.coords = coords
        self.origin = m
        self.study = replace(study, team=team)
        self.steps = np.zeros(len(coords))
        self.logs = np.zeros(len(coords))
        self.factors = np.zeros(len(coords))
        proposed = study.team.ranges(original)
        for k, j in enumerate(coords):
            if k < add:
                self.steps[k] = offer["radii"][k]
                continue
            before = j if j < n else j - add
            x = m["point"][j]
            if wide:
                self.logs[k] = _span(study.team, before, x)
            if self.logs[k] > 0:
                self.steps[k] = abs(x) * math.expm1(self.logs[k])
                self.factors[k] = x / self.steps[k]
            else:
                self.steps[k] = proposed[before]
                if j >= n + add:
                    self.steps[k] = min(self.steps[k], 0.35 * abs(x))
        self.mask = self.logs > 0
        self.engine = numeric.Engine(
            numeric.bundle(team, m), grid["fit"], coords, self.steps
        )

    def displacement(self, z):
        a = np.asarray(z, float)
        if (
            a.shape != self.steps.shape
            or np.any(abs(a) > 1 + 1e-10)
            or not np.isfinite(a).all()
        ):
            raise ValueError("Bad displacement")
        s = self.mask
        v = a.copy()
        v[s] = self.factors[s] * np.expm1(a[s] * self.logs[s])
        return v

    def model(self, z):
        return system.shift(self.origin, self.coords, self.steps, self.displacement(z))

    def __call__(self, z):
        a = np.zeros_like(self.steps) if z is None else np.asarray(z, float)
        y, jac = self.engine(self.displacement(a))
        factor = np.ones_like(a)
        s = self.mask
        factor[s] = self.factors[s] * self.logs[s] * np.exp(a[s] * self.logs[s])
        return y, jac * factor


def _run(study: shapes.Study, grid, refs, focus, ranked, tag, offer=None, wide=False):
    transform = Transform(study, grid, refs[-1], ranked, offer, wide)
    local = transform.study
    receipt = orion_response_fit.solve(
        study.rows, local.team.law.targets, transform, focus=focus, limit=trial.LIMIT
    )
    engine = transform.engine
    if (
        not 0 <= engine.calls == receipt["calls"] <= trial.LIMIT
        or len(receipt["checkpoints"]) > 3
    ):
        raise ValueError("Unbound response budget")
    log = {
        "tag": tag,
        "from": refs[-1]["id"],
        "calls": engine.calls,
        "derivative_replays": engine.forward.calls if engine.forward else 0,
        "status": receipt["diagnostics"]["stop"],
        "coords": transform.coords,
        "log_span": transform.logs.tolist(),
        "steps": transform.steps.tolist(),
        "integrations": 0,
        "offer": offer,
        "audits": [],
    }
    checks = []
    for i, z in enumerate(receipt["checkpoints"]):
        m = transform.model(z)
        result = local.review(m, grid)
        log["integrations"] += result["integrations"]
        name = f"{tag}-audit{i}"
        pair = None
        if "report" in result:
            pair = policy.match(result["report"], focus)
            # A separate replay at the coarser audit resolution.
            coarse = numeric.replay(local.team, m, grid["check"])
            log["integrations"] += 1
            contrast = policy.match(local.report(m, coarse), focus)
            result["coarse_adequate"] = contrast["adequate"]
            result["coarse_pair"] = contrast
        issues = policy.guard(result, refs, focus=focus)
        log["audits"].append(
            {
                "id": name,
                "violations": issues,
                "contrast": pair,
                "nmse": result.get("report", {}).get("nmse"),
                "z": z,
            }
        )
        checks.append(
            {"id": name, "review": result, "model": m, "route": transform.route}
        )
    return {"slot": log, "diagnostics": receipt["diagnostics"], "checks": checks}


def recover(
    job: search.Search, proof: dict, refs: list[dict]
) -> tuple[dict, list, dict]:
    study, grid = job.study, job.grid
    inc = refs[-1]
    focus = policy.missing(inc["review"]["report"], study.rows, study.team.law.targets)
    info = {"focus": focus, "refit": None, "graph": None}
    if not focus:
        return inc, [], info | {"outcome": "no_failed_informative_response"}
    scope = [focus, inc["model"], [a["id"] for a in refs]]
    info["refit"] = job.save(
        "sensitivity",
        scope,
        lambda: nominate.coordinates(study, grid, inc["model"], focus),
    )
    ranked = info["refit"]["ranked"]
    attempts = []

    def attempt(tag, offer=None, wide=False):
        record = job.save(
            tag,
            [scope, ranked, offer, wide],
            lambda: _run(study, grid, refs, focus, ranked, tag, offer, wide),
        )
        log = record["slot"]
        attempts.append(log)
        return [
            v
            for v, x in zip(record["checks"], log["audits"], strict=True)
            if not x["violations"]
        ]

    if ranked:
        for k in (0, 1):
            if k and not any(
                _span(study.team, j, inc["model"]["point"][j]) > 0
                for j in ranked[: placement.BLOCK + 1]
            ):
                break
            success = attempt(f"focused{k}", wide=bool(k))
            if success:
                return (
                    policy.simplest(success),
                    attempts,
                    info | {"outcome": "refit_repaired"},
                )
    info["graph"] = job.save(
        "graph-ranking",
        scope,
        lambda: nominate.shortlist(study, proof, grid, inc["model"], focus),
    )
    candidates = []
    for i, offer in enumerate(info["graph"]["attempts"]):
        candidates.extend(attempt(f"route{i}", offer, wide=True))
    if not candidates:
        reason = (
            "no_legal_route"
            if not info["graph"]["legal"]
            else (
                "no_qualifying_repair"
                if attempts and info["graph"]["attempts"]
                else "unresolved_screen"
            )
        )
        return inc, attempts, info | {"outcome": reason}
    selected = policy.simplest(candidates)
    wiring.admissible(
        study.team, study.record, proof, selected["route"], focus["target"]
    )
    return selected, attempts, info | {"outcome": "graph_repaired"}
