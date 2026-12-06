"""Check constrained-envelope slopes at a fit chosen by its training NMSE."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import lsq_linear

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import compare_profile_optimizers as bench

profile, local = bench.pilot.protected, bench.pilot.local
ACTIVE, PRIMAL, STATIONARY, STEP = 5e-7, 1e-9, 2e-7, 1e-5


def active_duals(a, b, h, rhs, x):
    """Reconstruct nonnegative multipliers for ||Ax+b||² with Hx >= rhs."""
    grad, slack = 2 * a.T @ (a @ x + b), h @ x - rhs
    if min(slack, default=0.0) < -PRIMAL:
        raise ValueError("Primal point fails original inequality")
    active = np.flatnonzero(slack <= ACTIVE)
    rows = h[active]
    scale = np.linalg.norm(rows, axis=1)
    if (scale == 0).any():
        raise ValueError("Uninformative active row")
    dual = np.empty(0)
    if len(active):
        sol = lsq_linear(
            (rows / scale[:, None]).T,
            grad,
            bounds=(0, np.inf),
            method="bvls",
            tol=1e-13,
            max_iter=1000,
        )
        if not sol.success:
            raise ValueError("Multiplier reconstruction failed")
        dual = sol.x / scale
    stationarity = float(np.max(np.abs(rows.T @ dual - grad)))
    complementarity = float(np.max(np.abs(dual * slack[active]), initial=0))
    if max(stationarity, complementarity) > STATIONARY:
        raise ValueError("Reconstructed multipliers fail KKT")
    return (
        active,
        dual,
        {
            "stationarity": stationarity,
            "complementarity": complementarity,
            "min_slack": float(min(slack, default=0.0)),
        },
    )


def labels(problem, endpoints, bounds, ranges):
    """Row names in the order of the unreduced sampled constraints."""
    names = [
        f"{r['event']}/{r['feature']}/{side}"
        for r in endpoints
        for side in ("low", "high")
    ]
    names += [f"{r['event']}/turn/{r['first']}-{r['last']}" for r in problem.turns]
    names += [
        f"contrast/{'rise' if r['sign'] > 0 else 'fall'}/{r['index']}" for r in bounds
    ]
    for r in problem.quiet:
        names.extend(
            f"{r['event']}/quiet/{kind}/{i}"
            for kind in ("point_low", "point_high", "range_low", "range_high")
            for i in range(len(r["observed_values"]))
        )
    for r in ranges:
        names.extend(
            f"{r['event']}/excursion/{side}/{i}"
            for side in ("low", "high")
            for i in range(len(problem.events[r["event"]].time))
        )
    return names


def point_check(problem, term, endpoints, ranges, bounds, row, solve):
    """Use centered design differences in the Lagrangian and independently refit."""
    pair = row["rates"]
    fitted = solve(pair)
    if fitted["status"] != "conditional_optimum" or fitted["certificate"]["safety_pad"]:
        raise ValueError("The envelope check requires an unpadded reference optimum")

    def design(rates):
        base, basis, d, off, a, b = profile.ep._design(problem, *rates, term)
        h, rhs, _ = profile._base_rows(problem, endpoints, d, off, bounds, term, rates)
        a, h, rhs = profile.ep.quiet._joint_design(a, h, rhs, d, off, problem.quiet)
        a, h, rhs = profile._extend(a, h, rhs, d, off, ranges)
        return base, basis, d, off, a, b, h, rhs

    base, basis, cols, offset, a, b, h, rhs = design(pair)
    m = fitted["model"]
    theta = np.array([t["coefficient"] for t in m["terms"]])
    x = list(np.linalg.lstsq(basis, theta - base, rcond=None)[0])
    x.extend(
        [
            m["gain"],
            m["latent_initial"],
            m["quadratic"]["coefficient"],
            m["quadratic_memory"]["coefficient"],
        ]
    )
    curves = {k: offset[k] + v @ x for k, v in cols.items()}
    for r in (*problem.quiet, *ranges):
        y = curves[r["event"]]
        width = r["tolerance"] + r.get("observed_range", 0.0)
        x.append((max(y) - width + min(y)) / 2 - y[0])
    x = np.array(x)
    vals = [np.sum((a @ x + b) ** 2), fitted["train_nmse"], row["fit_nmse"]]
    if not np.allclose(vals, vals[0], rtol=1e-11, atol=1e-14):
        raise ValueError("Archived and reconstructed objectives differ")
    active, dual, kkt = active_duals(a, b, h, rhs, x)
    names = labels(problem, endpoints, bounds, ranges)
    if len(names) != len(h):
        raise ValueError("Constraint rows do not match their names")
    result = []
    for j, label in enumerate(("log_abs_feedback", "log_decay")):
        probes = []
        for direction in (-1, 1):
            rates = list(pair)
            rates[j] *= np.exp(direction * STEP)
            _, _, _, _, a1, b1, h1, r1 = design(rates)
            frozen = float(np.sum((a1 @ x + b1) ** 2))
            trial = solve(rates)
            probes.append(
                {
                    "direction": direction,
                    "status": trial["status"],
                    "safety_pad": trial.get("certificate", {}).get("safety_pad"),
                    "frozen": frozen,
                    "envelope": float(frozen - dual @ (h1[active] @ x - r1[active])),
                    "profile": trial.get("train_nmse"),
                }
            )
        slopes = {
            k: (probes[1][k] - probes[0][k]) / (2 * STEP)
            if all(p[k] is not None for p in probes)
            else None
            for k in ("frozen", "envelope", "profile")
        }
        result.append({"coordinate": label, "slopes": slopes, "perturbations": probes})
    return {
        "rates": pair,
        "fit_nmse": vals[0],
        "reference_certificate": fitted["certificate"],
        "total_rows": len(h),
        "active": [
            {"row": names[i], "multiplier": value}
            for i, value in zip(active, dual, strict=True)
        ],
        "kkt": kkt,
        "derivatives": result,
    }


def experiment(root, public, history, source, reference, timing, *, replay=False):
    """Verify fitting lineage and save the pointwise derivative comparison."""
    ancestor, upstream = local.prior._verify_sources(public, history, source)
    fixed = sealed_read(reference / "plan.json")
    roster = sealed_read(reference / "even/roster.json")
    search = sealed_read(reference / "even/search.json")
    saved = sealed_read(source / "even/fitting.json")
    old = sealed_read(timing / "plan.json")
    summary = sealed_read(timing / "summary.json")
    local.check(
        old["protocol"] == "matched-profile-optimizer-timing-1"
        and summary["plan"] == old["artifact_sha256"]
        and all(
            old["code"].get(k) == v
            for k, v in local._code(bench.pilot, profile).items()
        )
        and old["source"] == search["artifact_sha256"]
        and search["roster"] == roster["artifact_sha256"]
        and roster["plan"] == fixed["artifact_sha256"]
        and roster["source"] == saved["artifact_sha256"]
        and saved["plan"] == ancestor["artifact_sha256"]
        and ancestor["public_train_sha256"] == fixed["train_sha256"] == old["training"],
        "Point or fitting problem differs",
    )
    row = summary["arms"]["gradient"]["best_eligible"]
    if row is None:
        raise ValueError("Missing verified point")
    plan = sealed_write(
        root / "plan.json",
        {
            "timing": summary["artifact_sha256"],
            "timing_producer_sha256": old["code"]["compare_profile_optimizers.py"],
            "code": local.prior._hash(Path(__file__)),
            "step": STEP,
            "active_tolerance": ACTIVE,
            "primal_tolerance": PRIMAL,
            "stationarity_complementarity_tolerance": STATIONARY,
            "rates": row["rates"],
        },
    )
    data = local.paths.prior.fixed.pilot.load_rows(public, "train")
    g = saved["group"]
    rec, f, _, p, _ = local.paths._source(history, upstream, "even", data)
    local.check(
        rec["artifact_sha256"] == g["source_receipt"]
        and g["events"] == [e["id"] for e in f] == roster["events"]
        and all(k.startswith("train_") for k in g["events"]),
        "Fitting events differ",
    )
    t, driver = (upstream["structure"][k] for k in ("target", "driver"))
    problem = local.paths.solver.prepare(
        p["model"], f, g["turns"], g["quiet"], driver=driver
    )
    term = g["nomination"]["nominated"][roster["grid"]["term_index"]]
    end, ranges = roster["obligations"], roster["ranges"]
    bounds = local.prior.signed_bounds(
        [local.paths.capacity.prepare_contrast(f, t, w) for w in g["witnesses"]],
        t,
        bench.pilot.FRACTION,
    )

    receipts = {}

    def solve(rates):
        key = local.paths.digest([plan["artifact_sha256"], rates])

        def calculate():
            t0 = perf_counter()
            fit = profile.fit_cell(
                problem,
                *rates,
                term,
                contrast_bounds=bounds,
                endpoints=end,
                ranges=ranges,
            )
            return {"fit": fit, "seconds": perf_counter() - t0}

        entry = local._checkpoint(root / "fits" / key, key, replay, calculate)
        receipts[key] = entry
        return entry["fit"]

    result = point_check(problem, term, end, ranges, bounds, row, solve)
    cost = {
        "conditional_fits": len(receipts),
        "profile_solve_replay_seconds": sum(r["seconds"] for r in receipts.values()),
    }
    return sealed_write(
        root / "summary.json", {"plan": plan["artifact_sha256"], **result, **cost}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "history", "source", "reference", "timing"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    with _lock(args.root):
        print(json.dumps(experiment(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
