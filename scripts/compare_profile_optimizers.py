"""Time matched rate optimizers with complete conditional refits on fitting events."""

from __future__ import annotations

import argparse
import json
import os
import platform
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_continuous_range_profile as pilot
from scripts import run_range_constrained_rates as fixed

STEP = 1e-4  # fraction of each coordinate's log-rate span
METHODS = ("simplex", "gradient")


class _StopSearch(Exception):
    """Stop before spending an unregistered profile or taking an undefined gradient."""


def optimize_start(method, pairs, design, start, evaluate):
    """Run one bounded search. Count derivative probes, repeated visits and failures."""
    if method not in METHODS:
        raise ValueError("Unknown rate optimizer")
    pairs = np.array(pairs)
    logs = np.log(np.abs(pairs))
    low, high = logs.min(axis=0), logs.max(axis=0)
    span, origin = high - low, logs[start]
    trace = []
    gradients = []
    # Preserve exact grid values (including a shared start) after exponentiation.
    axes = [
        {float(z): float(v) for z, v in zip(logs[:, j], pairs[:, j], strict=True)}
        for j in range(2)
    ]

    def probe(z, role):
        if len(trace) >= design["max_requests_per_start"]:
            raise _StopSearch("profile_budget")
        rates = [
            axes[j].get(float(z[j]), float(np.copysign(np.exp(z[j]), pairs[0, j])))
            for j in range(2)
        ]
        row = evaluate(rates)
        trace.append({"rates": rates, "role": role, **row})
        loss = row.get("fit_nmse")
        return None if loss is None else loss / (1.0 + loss)

    def objective(z):
        score = probe(z, "objective")
        return 1.0 if score is None else score

    def differentiate(z, score):
        """Use a feasible one-sided probe; try the other side when it exists."""
        gradient = []
        for j in range(2):
            step = STEP * span[j]
            sign = 1 if z[j] + step <= high[j] else -1
            for direction in (sign, -sign):
                p = z.copy()
                p[j] += direction * step
                if p[j] < low[j] or p[j] > high[j]:
                    continue
                shifted = probe(p, "difference")
                if shifted is not None:
                    gradient.append((shifted - score) / (p[j] - z[j]))
                    break
            else:
                raise _StopSearch("no_verified_difference")
        gradients.append({"log_rates": z.tolist(), "gradient": gradient})
        return np.array(gradient)

    def loss_gradient(z):
        score = probe(z, "objective")
        if score is None:
            # A failed trial can be rejected by the line search. Its slope is unknown.
            return 1.0, np.zeros(2)
        return score, differentiate(z, score)

    bounds = list(zip(low, high, strict=True))
    try:
        if method == "simplex":
            simplex = np.tile(origin, (3, 1))
            for j in range(2):
                delta = design["initial_simplex_box_fraction"] * span[j]
                simplex[j + 1, j] += delta if origin[j] + delta <= high[j] else -delta
            result = minimize(
                objective,
                origin,
                method="Nelder-Mead",
                bounds=bounds,
                options={
                    "initial_simplex": simplex,
                    "xatol": 0,
                    "fatol": 0,
                    "maxfev": design["max_requests_per_start"],
                },
            )
        else:
            result = minimize(
                loss_gradient,
                origin,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"ftol": 1e-14, "gtol": 1e-9},
            )
        reason = str(result.message)
    except _StopSearch as stop:
        reason = str(stop)
    return {
        "start_index": start,
        "trace": trace,
        "gradients": gradients,
        "stop": reason,
    }


def check_initial_gradient(attempt, evaluate):
    """Repeat the first slope calculation with half-steps after search decisions."""
    if not attempt["gradients"]:
        return []
    trace = attempt["trace"]
    start = np.array(trace[0]["rates"])
    if trace[0]["fit_nmse"] is None:
        return []
    score = trace[0]["fit_nmse"] / (1 + trace[0]["fit_nmse"])
    first = attempt["gradients"][0]
    if not np.allclose(np.log(abs(start)), first["log_rates"], rtol=0, atol=1e-15):
        return []
    checked = []
    for r in trace[1:]:
        if r["role"] != "difference":
            break
        if r["fit_nmse"] is None:
            continue
        delta = np.log(np.abs(r["rates"]) / abs(start))
        indices = np.flatnonzero(abs(delta) > 1e-13)
        if len(indices) != 1:
            raise ValueError("Invalid single-coordinate difference probe")
        j = int(indices[0])
        near = evaluate((start * np.exp(delta / 2)).tolist())
        loss = near["fit_nmse"]
        half = None if loss is None else (loss / (1 + loss) - score) / (delta[j] / 2)
        checked.append(
            {
                "axis": j,
                "step": delta[j],
                "slope": first["gradient"][j],
                "half_step_slope": half,
                "probe": near,
            }
        )
    return checked


def experiment(root, public, history, source, reference, *, replay=False):
    """Use archived fitting data to reconstruct one protected optimization problem."""
    run = pilot.local
    ancestor, upstream = run.prior._verify_sources(public, history, source)
    old = sealed_read(reference / "plan.json")
    roster = sealed_read(reference / "even/roster.json")
    saved = sealed_read(source / "even/fitting.json")
    search = sealed_read(reference / "even/search.json")
    group = saved["group"]
    run.check(
        old["protocol"] == "range-constrained-rates-1"
        and old["code"] == run._code(fixed, pilot.protected, run, run.ceiling, run.ep)
        and old["train_sha256"] == ancestor["public_train_sha256"]
        and roster["plan"] == old["artifact_sha256"]
        and roster["source"] == saved["artifact_sha256"]
        and roster["events"] == group["events"]
        and saved["plan"] == ancestor["artifact_sha256"]
        and search["roster"] == roster["artifact_sha256"],
        "Inconsistent fitting artifacts",
    )
    grid = roster["grid"]
    design = (
        pilot.rate_design(grid, search["outcomes"], pilot.PER_START) if grid else None
    )
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "matched-profile-optimizer-timing-1",
            "source": search["artifact_sha256"],
            "training": old["train_sha256"],
            "design": design,
            "difference_step": STEP,
            "host": platform.machine(),
            "thread_settings": {
                k: os.environ.get(k)
                for k in (
                    "VECLIB_MAXIMUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                )
            },
            "code": run._code(pilot, pilot.protected)
            | {Path(__file__).name: run.prior._hash(Path(__file__))},
        },
    )
    if replay:
        sealed_read(root / "summary.json")
    if design is None:
        return sealed_write(
            root / "summary.json",
            {"plan": plan["artifact_sha256"], "status": "no_feasible_starts"},
        )
    data = run.paths.prior.fixed.pilot.load_rows(public, "train")
    rec, fitting, rates, parent, _ = run.paths._source(history, upstream, "even", data)
    run.check(
        group["source_receipt"] == rec["artifact_sha256"]
        and rates == group["rates"]
        and group["events"] == [e["id"] for e in fitting] == sorted(data)[::2]
        and all(k.startswith("train_") for k in data),
        "Fitting events differ",
    )
    target, driver = (upstream["structure"][k] for k in ("target", "driver"))
    problem = run.paths.solver.prepare(
        parent["model"], fitting, group["turns"], group["quiet"], driver=driver
    )
    terms = group["nomination"]["nominated"]
    j = grid["term_index"]
    term = terms[j]
    endpoints = run.ep.endpoint_constraints(problem, parent["fitting"])
    ranges = pilot.protected.range_constraints(problem, parent["fitting"])
    run.check(
        roster["ranges"] == ranges
        and endpoints == roster["obligations"]
        and term["inputs"] == grid["term"],
        "Fitting obligations or term differ",
    )
    contrasts = [
        run.paths.capacity.prepare_contrast(fitting, target, w)
        for w in group["witnesses"]
    ]
    bounds = run.prior.signed_bounds(contrasts, target, pilot.FRACTION)
    starts = design["start_indices"]
    runs = {method: [] for method in METHODS}

    def evaluate(method, rates):
        name = run.paths.digest(rates)

        def measure():
            t0 = perf_counter()
            fit = pilot.protected.fit_cell(
                problem,
                *rates,
                term,
                contrast_bounds=bounds,
                endpoints=endpoints,
                ranges=ranges,
            )
            key = f"{j:02}/{name}/1-8"
            _, outcomes = run.prior._features(
                fitting,
                group,
                target,
                {key: (pilot.FRACTION, fit)},
                terms,
                contrasts,
                parent,
            )
            result = outcomes[key]
            return {
                "seconds": perf_counter() - t0,
                "id": name,
                "status": result["status"],
                "fit_nmse": result.get("fit_nmse"),
                "eligible": bool(result.get("eligible") and result.get("reversed")),
            }

        identity = run.paths.digest([plan["artifact_sha256"], method, rates])
        return run._checkpoint(root / method / name, identity, replay, measure)

    for i, start in enumerate(starts):
        for method in METHODS if i % 2 == 0 else reversed(METHODS):
            runs[method].append(
                optimize_start(
                    method,
                    grid["pairs"],
                    design,
                    start,
                    lambda p, m=method: evaluate(m, p),
                )
            )
    arms = {}
    for method, attempts in runs.items():
        trace = [r for a in attempts for r in a["trace"]]
        rows = {r["id"]: r for r in trace}
        qualified = [r for r in rows.values() if r["eligible"]]
        best = min(qualified, key=lambda r: r["fit_nmse"], default=None)
        arms[method] = {
            "requests": len(trace),
            "physical_profiles": len(rows),
            "roles": dict(Counter(r["role"] for r in trace)),
            "verified": sum(r["fit_nmse"] is not None for r in rows.values()),
            "eligible": len(qualified),
            "best_eligible": best,
            "profile_seconds": sum(r["seconds"] for r in rows.values()),
            "attempts": attempts,
        }
    audits = [
        check_initial_gradient(a, lambda p: evaluate("half-step-audit", p))
        for a in runs["gradient"]
    ]
    return sealed_write(
        root / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "status": "complete",
            "arms": arms,
            "post_search_gradient_checks": audits,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "public", "history", "source", "reference"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    with _lock(args.root):
        result = experiment(**vars(args))
    print(
        json.dumps(
            {
                k: {s: v for s, v in arm.items() if s != "attempts"}
                for k, arm in result.get("arms", {}).items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
