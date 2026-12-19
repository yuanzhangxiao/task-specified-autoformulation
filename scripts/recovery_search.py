"""Training-only parameter and memory alternatives for unsupported forecasts."""

from __future__ import annotations

from math import log
from pathlib import Path

import numpy as np

from autoformalism.research import input_contrast_revision, integrated_roster
from autoformalism.staged_topology import content_hash
from scripts import profile_recovery
from scripts import protected_response as checks
from scripts.run_public_cstr_discovery import checkpoint


def alternatives(contract, train, spec, seed):
    """Nest the unchanged model before probing any informative rare schedules."""
    e = checks._engine(contract, spec, train, seed, 2)
    a = profile_recovery.Profile(e)
    yield "original", spec
    seen = set()
    signals = set(
        contract["external_inputs"]
        + contract.get("auxiliaries", [])
        + contract.get("fixed_covariates", [])
    )
    for p in a.contrasts["pairs"]:
        u, y = p["driver"], p["target"]
        if not p["mandatory"] or not p["informative"] or (u, y) in seen:
            continue
        seen.add((u, y))
        if spec["graph"]["variable_types"][y] != "differential":
            continue
        direct = u in spec["graph"]["sources"][y]
        finding = {"status": "revise", "target": y, "driver": u}
        revised = input_contrast_revision.edit(
            spec, spec["formula"], finding, "filtered" if direct else "both", signals
        )
        rate = revised["revision"]["free"][0]
        dt = max(max(np.diff(r.time)) for r in e.rows)
        duration = np.median([r.time[-1] - r.time[0] for r in e.rows])
        revised["formula"]["parameters"][rate] = -log(dt * (duration / dt) ** 0.25)
        if not integrated_roster.forbidden_uses(contract, revised):
            yield "memory-" + str(len(seen)), revised


def scan(engine, point, path: Path, *, sweeps=2):
    """Re-solve the entire gain block for every trial log rate."""
    profile = profile_recovery.Profile(engine)
    key = content_hash(
        [
            engine.contract,
            engine.spec,
            engine.train,
            engine.substeps,
            point,
            profile.names,
        ]
    )

    def evaluate(p: dict):
        try:
            return profile.solve(p)
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            return {"failure": str(exc)}

    def cell(i, p):
        return checkpoint(path, str(i), content_hash([key, p]), lambda: evaluate(p))

    history = []
    best = None
    for turn in range(sweeps):
        for k in [None, *profile.rates]:
            if k is None and turn:
                continue
            center = best["parameters"] if best else point
            for step in [-1, 1] if k else [0]:
                sample = center.copy()
                if k:
                    sample[k] += step * log(2.0) / (turn + 1)
                trial = cell(len(history), sample)
                history.append(
                    {
                        a: v
                        for a, v in trial.items()
                        if a in ("nmse", "objective", "failure", "rollouts")
                    }
                )
                if "objective" in trial and (
                    not best or trial["objective"] < best["objective"]
                ):
                    best = trial
    return {"history": history, "best": best}


def replay(e, point):
    """Re-evaluate fit eligibility, interval domains and input responses."""
    v = {"parameters": point}
    r = e.replay(v)
    if not r:
        return {"failures": v["replay_reasons"]}
    _, measured = r
    report = checks.fit._describe(e, *r)
    shape = checks.release.response_shape.assess(report, measured["curves"])
    report["response_shape"] = shape
    interval = checks.release.guarded_fit.check(e, point)
    failures = report["reasons"] + interval["reasons"]
    if shape["status"] == "mismatch":
        failures.append("shape")
    if report["contrasts"]["failures"] or report["contrasts"]["unresolved"]:
        failures.append("contrast")
    return {
        "report": report,
        "interval": interval,
        "failures": failures,
        "nmse": measured["nmse"],
        "per_target": measured["per_target"],
        "shape": shape["status"],
    }
