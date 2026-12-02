"""Test generated nested equations on two fitting events with known glucose."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import witness_revision as rules
from scripts import check_t2_saturating_meal_capacity as prior
from scripts import t2_witness_revision as model
from scripts.report_t2_peak_recovery_fit import plot_split_curves

DEFAULT = prior.DEFAULT.parent / "t2-witness-revision-v1"
SEEDS = (215, 216, 217)


def simulate(exp, edit, x):
    """Use the same endogenous insulin equation as the unconditional T2 study."""
    ep = exp.fit | {"parameters": exp.parameters(x[:6])}
    y = model._insulin(exp.drives, exp.f, ep, edit, x[-1] if edit else 0.0)
    return y[:, :: exp.f.substeps]


def constrained_search(exp, edit, start, *, budget: int, seed: int):
    """Minimize extra drawdown with peak timing, height and recovery constraints.

    Count every new physical evaluation, including finite differences. Rank only
    parameter vectors for which the two required peaks and recovery survive.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError("Require a positive evaluation budget")
    random = np.random.default_rng(seed)
    bounds = np.vstack((exp.bounds, edit.bounds)) if edit else exp.bounds
    x = np.r_[start, 0.0] if edit else start.copy()
    best, rank, calls, passing, restarts = x.copy(), None, 0, 0, 0
    last = result = None

    class Exhausted(Exception):
        pass

    def score(v):
        nonlocal best, rank, calls, passing, last, result
        if np.array_equal(v, last):
            return result
        if calls >= budget:
            raise Exhausted
        calls += 1
        y = simulate(exp, edit, v)
        extra = prior.extra_prominence(exp, y)
        rmse = float(np.sqrt(np.mean((y - exp.y) ** 2)))
        if extra is not None:
            passing += int(extra < 10)
            key = (extra >= 10, extra if extra >= 10 else rmse, rmse)
            if rank is None or key < rank:
                rank, best = key, v.copy()
        margins, drop = prior.required_margins(exp, y)
        last, result = v.copy(), (drop + 0.0001 * rmse, margins)
        return result

    score(x)
    if rank is None:
        raise ValueError("Inherited linear fit fails the conditional safeguards")
    try:
        while calls < budget:
            if restarts:
                x = best.copy()
                x[:6] += random.normal(size=6) * [0.2, 0.35, 0.25, 0.15, 0.20, 0.08]
                # Draw once in every arm to preserve the shared restart sequence.
                u = random.random()
                if edit:
                    lo, hi = edit.bounds
                    x[-1] = lo + (hi - lo) * u
            result_fit = minimize(
                lambda v: score(v)[0],
                np.clip(x, *bounds.T),
                method="SLSQP",
                bounds=bounds,
                constraints=[{"type": "ineq", "fun": lambda v: score(v)[1]}],
                options={"maxiter": 110, "ftol": 1e-9},
            )
            score(result_fit.x)
            restarts += 1
    except Exhausted:
        pass
    return {
        "x": best.tolist(),
        "rank": list(rank),
        "physical_evaluations": calls,
        "passing_evaluations": passing,
        "completed_local_runs": restarts,
        "seed": seed,
    }


def assess(exp, edit, x):
    """Independently measure the prominence and all frozen feature gates."""
    predicted = simulate(exp, edit, x)
    events, metrics = {}, {}
    for i, (row, pred) in enumerate(zip(exp.rows, predicted, strict=True)):
        key = row["trajectory_id"]
        metrics[key] = prior.previous.refine.event_metrics(row, pred)
        events[key] = rules.peak_witness(
            exp.t,
            exp.y[i],
            pred,
            onset=exp.t[exp.onsets[i]],
            prominence=10,
            timing=10,
            height=exp.tolerance[i],
        )
    checks = prior.previous.verdict(metrics)
    return {
        "extra_prominence_under_guards": prior.extra_prominence(exp, predicted),
        "joint_pass": all(all(e.values()) for e in checks.values()),
        "checks": checks,
        "metrics": metrics,
        "witnesses": events,
    }


def run(root=DEFAULT, *, budget=3000):
    """Profile all grammar alternatives with one common nested linear warm start."""
    archive = sealed_read(prior.DEFAULT / "capacity.json")
    fit = sealed_read(prior.grid.study.DEFAULT / "fits/fold0/secretion_routed.json")
    cohort = prior.grid.study.primary.prior.base.load_rows()
    rows = [cohort[k] for k in prior.grid.EVENTS]
    if (
        archive["source_model"] != fit["artifact_sha256"]
        or archive["row_digest"] != content_sha256(rows)
        or not set(prior.grid.EVENTS) <= set(fit["value"]["fit_ids"])
    ):
        raise ValueError("Conditional capacity inputs differ")
    ep = fit["value"]
    n = ep["reference"]["substeps"]
    native, fine = (prior.SplitMeal(ep, rows, step) for step in (n, 4 * n))
    parent = archive["arms"]["linear"]["best"]
    start = native.vector(parent["parameters"])
    fine0 = simulate(fine, None, start)
    for k, y in zip(prior.grid.EVENTS, fine0, strict=True):
        np.testing.assert_allclose(
            y, parent["curves"][k]["predicted"], atol=1e-9, rtol=1e-12
        )
    before = assess(native, None, start)
    names = list(model.GAINS)
    options = (None, *rules.edits(names, before["witnesses"].values()))
    identity = {
        "protocol": "t2-two-split-meal-witness-capacity-1",
        "warm_start_source": archive["artifact_sha256"],
        "source_model": fit["artifact_sha256"],
        "events": list(prior.grid.EVENTS),
        "row_digest": content_sha256(rows),
        "warm_start": start.tolist(),
        "seeds": list(SEEDS),
        "physical_evaluations_per_arm_seed": budget,
        "code": {
            module.__name__: sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (prior, prior.previous, model, rules)
        }
        | {"diagnostic": sha256(Path(__file__).read_bytes()).hexdigest()},
        "measured_glucose_supplied": True,
        "selection_or_omitted_events_used": False,
    }
    cache = root / "split-capacity-fits" / content_sha256(identity)[:16]
    fits, best = {}, {}
    for edit in options:
        key = edit.key if edit else "linear"
        fits[key] = []
        for seed in SEEDS:
            rec = prior.grid.study.primary.prior.cached(
                cache / f"{key.replace(':', '-')}-{seed}.json",
                identity | {"edit": key, "seed": seed},
                lambda edit=edit, seed=seed: constrained_search(
                    native, edit, start, budget=budget, seed=seed
                ),
            )
            fits[key].append(rec["value"] | {"receipt": rec["artifact_sha256"]})
        # The finer solver is an independent replay, never a selection input.
        winner = min(fits[key], key=lambda r: (r["rank"], r["seed"]))
        x = np.array(winner["x"])
        best[key] = winner | {
            "parameters": native.parameters(x[:6]),
            "shape_coefficient": float(x[-1]) if edit else 0.0,
            "native": assess(native, edit, x),
            "fine": assess(fine, edit, x),
        }
    labels = {
        "linear": "Linear",
        "saturate:glucose": "Saturating glucose",
        "gate:meal:glucose": "Glucose-modulated meal",
    }
    curves = {
        row["trajectory_id"]: {
            "time": fine.t,
            "observed": row["targets"]["I"],
            "meal": row["inputs"][prior.grid.study.engine.base.ode.MEAL],
            "predictions": {},
        }
        for row in rows
    }
    for edit in options:
        key = edit.key if edit else "linear"
        if key in labels:
            y = simulate(fine, edit, np.asarray(best[key]["x"]))
            for name, curve in zip(curves, y, strict=True):
                curves[name]["predictions"][labels[key]] = curve
    plot_split_curves(curves, root / "split-capacity.png")
    return sealed_write(
        root / "split-capacity.json",
        identity
        | {
            "parent": before,
            "parent_fine": assess(fine, None, start),
            "fits": fits,
            "best": best,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=DEFAULT)
    cli.add_argument("--budget", type=int, default=3000)
    args = cli.parse_args()
    summary = run(args.output, budget=args.budget)
    print(summary["artifact_sha256"])
    for name, entry in summary["best"].items():
        print(
            name,
            entry["fine"]["extra_prominence_under_guards"],
            entry["fine"]["joint_pass"],
        )
