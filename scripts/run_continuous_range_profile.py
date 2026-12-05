"""Compare fixed and continuously optimized rates at one protected reversal demand."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import witness_range_fit as protected
from scripts import run_local_endpoint_rates as local

FRACTION = 1 / 8
PER_START = 18
SEPARATION = 0.25
STEP = 0.08


def rate_design(grid: dict, outcomes: dict, per_start: int) -> dict | None:
    """Choose two shared starts using previous fitting events, in the same box."""
    pairs = np.asarray(grid["pairs"], dtype=float)
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or not np.isfinite(pairs).all()
        or (pairs[:, 1] <= 0).any()
        or not (np.all(pairs[:, 0] < 0) or np.all(pairs[:, 0] > 0))
        or len(set(map(tuple, pairs))) != len(pairs)
    ):
        raise ValueError("Need distinct fixed-sign feedback rates and positive decays")
    logs = np.log(np.abs(pairs))
    span = np.ptp(logs, axis=0)
    if np.any(span == 0) or not 3 <= per_start <= len(pairs) // 2:
        raise ValueError("Need a two-dimensional box with room for both search budgets")
    coordinates = (logs - logs.min(axis=0)) / span
    ranked = sorted(
        (len(row["lost_features"]), row["fit_nmse"], int(key.split("/")[1]))
        for key, row in outcomes.items()
        if row.get("fraction") == FRACTION and "fit_nmse" in row and row["reversed"]
    )
    if len(ranked) < 2:
        return None
    first = ranked[0][2]
    remaining = [idx for _, _, idx in ranked[1:]]
    distances = np.linalg.norm(coordinates - coordinates[first], axis=1)
    second = next(
        (idx for idx in remaining if distances[idx] >= SEPARATION),
        max(remaining, key=lambda idx: distances[idx]),
    )
    starts = [first, second]
    order = list(starts)
    while len(order) < 2 * per_start:
        nearest = np.linalg.norm(
            coordinates[:, None, :] - coordinates[order], axis=2
        ).min(axis=1)
        nearest[order] = -1
        order.append(int(np.argmax(nearest)))
    return {
        "starts": [grid["pairs"][idx] for idx in starts],
        "start_indices": starts,
        "grid_indices": order,
        "bounds": np.column_stack((pairs.min(axis=0), pairs.max(axis=0))).tolist(),
        "requests_per_arm": 2 * per_start,
        "max_requests_per_start": per_start,
        "signed_fraction": FRACTION,
        "initial_simplex_box_fraction": STEP,
        "preferred_start_separation": SEPARATION,
        "method": "bounded Nelder-Mead on log absolute rates; profile whole-event NMSE",
    }


def optimize(pairs: list, design: dict, evaluate) -> tuple[dict, list]:
    """Spend matching rate requests, preserving all evaluated iterates."""
    logs = np.log(np.abs(pairs))
    low, high = logs.min(axis=0), logs.max(axis=0)
    sign = np.sign(pairs[0][0])
    axes = [
        {float(v): float(pair[j]) for v, pair in zip(logs[:, j], pairs, strict=True)}
        for j in range(2)
    ]
    traces = {"grid": [], "continuous": []}

    def request(arm, pair, start=None):
        rec = evaluate(tuple(pair))
        traces[arm].append({"rates": list(pair), "start": start, **rec})
        # Map every positive finite loss below any infeasible/unverified point.
        loss = rec.get("fit_nmse")
        return 1.0 if loss is None else loss / (1 + loss)

    for index in design["grid_indices"]:
        request("grid", pairs[index])
    runs = []
    for i in design["start_indices"]:
        origin = logs[i]
        simplex = np.tile(origin, (3, 1))
        for j in range(2):
            delta = STEP * (high[j] - low[j])
            simplex[j + 1, j] += delta if origin[j] + delta <= high[j] else -delta

        def loss(z, i=i):
            # Preserve the exact archived floating-point values at shared grid points.
            pair = [
                axes[j].get(float(z[j]), float(np.exp(z[j])) * (sign if j == 0 else 1))
                for j in range(2)
            ]
            return request("continuous", pair, i)

        opt = minimize(
            loss,
            origin,
            bounds=list(zip(low, high, strict=True)),
            method="Nelder-Mead",
            options={
                "initial_simplex": simplex,
                "maxfev": design["max_requests_per_start"],
                "xatol": 0.0,
                "fatol": 0.0,
            },
        )
        runs.append(
            {"start_index": i, "requests": opt.nfev, "message": str(opt.message)}
        )
    return traces, runs


def describe(trace: list, grid: set) -> dict:
    """Separate numerical successes, shape eligibility, and actual distinct rates."""
    unique = {tuple(r["rates"]): r for r in trace}
    verified = [r for r in unique.values() if r.get("fit_nmse") is not None]
    eligible = [r for r in verified if r["eligible"]]

    def best(rows):
        return min(rows, key=lambda r: (r["fit_nmse"], r["id"]), default=None)

    return {
        "requests": len(trace),
        "unique_rates": len(unique),
        "duplicates": len(trace) - len(unique),
        "off_grid_requests": sum(tuple(r["rates"]) not in grid for r in trace),
        "off_grid_unique": len(set(unique) - grid),
        "statuses_at_unique_rates": dict(Counter(r["status"] for r in unique.values())),
        "verified": len(verified),
        "eligible": len(eligible),
        "best_verified": best(verified),
        "best_eligible": best(eligible),
        "trace": trace,
    }


def experiment(
    root: Path,
    public: Path,
    history: Path,
    source: Path,
    reference: Path,
    *,
    group_name="even",
    replay=False,
):
    """Use fitting receipts to choose rates before scoring training rotations."""
    if replay:
        sealed_read(root / "summary.json")
    ancestor, upstream = local.prior._verify_sources(public, history, source)
    old = sealed_read(reference / "plan.json")
    local.check(
        old["protocol"] == "local-endpoint-rate-search-1"
        and old["source"] == ancestor["artifact_sha256"]
        and old["train_sha256"] == ancestor["public_train_sha256"]
        and old["code"]
        == local._code(
            local.refine, local.ceiling, local.old, local.ep, local.prior, local
        ),
        "Local search source or code differs",
    )
    saved = sealed_read(source / group_name / "fitting.json")
    roster = sealed_read(reference / group_name / "roster.json")
    search = sealed_read(reference / group_name / "search.json")
    group = saved["group"]
    local.check(
        roster["plan"] == old["artifact_sha256"]
        and saved["plan"] == ancestor["artifact_sha256"]
        and roster["source"] == saved["artifact_sha256"]
        and roster["events"] == group["events"]
        and search["roster"] == roster["artifact_sha256"],
        "Mismatched fitting roster",
    )
    grid = roster["grid"]
    design = rate_design(grid, search["outcomes"], PER_START) if grid else None
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "continuous-protected-rate-pilot-1",
            "source": search["artifact_sha256"],
            "fitting": saved["artifact_sha256"],
            "train_sha256": old["train_sha256"],
            "code": local._code(protected, local)
            | {Path(__file__).name: local.prior._hash(Path(__file__))},
            "design": design,
            "fraction": FRACTION,
            "group": group_name,
        },
    )
    if design is None:
        return sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "status": "no_fitting_starts",
            },
        )
    data = local.paths.prior.fixed.pilot.load_rows(public, "train")
    target, driver = (upstream["structure"][k] for k in ("target", "driver"))
    rec, fitting, rates, parent, _ = local.paths._source(
        history, upstream, group_name, data
    )
    parity = {"even": 0, "odd": 1}[group_name]
    ids = sorted(data)
    local.check(
        len(ids) == 16
        and all(key.startswith("train_") for key in ids)
        and group["source_receipt"] == rec["artifact_sha256"]
        and group["events"] == ids[parity::2] == [row["id"] for row in fitting]
        and group["rates"] == rates
        and all(
            group[k] == rec["group"][k]
            for k in ("turns", "quiet", "nomination", "scale")
        ),
        "Fitting data or diagnostics differ",
    )
    terms = group["nomination"]["nominated"]
    j = grid["term_index"]
    local.check(terms[j]["inputs"] == grid["term"], "Different forcing term")
    problem = local.paths.solver.prepare(
        parent["model"], fitting, group["turns"], group["quiet"], driver=driver
    )
    endpoints = local.ep.endpoint_constraints(problem, parent["fitting"])
    local.check(endpoints == roster["obligations"], "Different endpoint obligations")
    ranges = protected.range_constraints(problem, parent["fitting"])
    contrasts = [
        local.paths.capacity.prepare_contrast(fitting, target, w)
        for w in group["witnesses"]
    ]
    bounds = local.prior.signed_bounds(contrasts, target, FRACTION)
    run_key = local.paths.digest([plan["artifact_sha256"], ranges, endpoints, bounds])
    evaluated, rows = {}, {}

    def evaluate(pair):
        if pair in evaluated:
            return evaluated[pair]
        key = local.paths.digest(list(pair))
        fit = local._checkpoint(
            root / "fits" / key,
            local.paths.digest([run_key, pair]),
            replay,
            lambda: protected.fit_cell(
                problem,
                *pair,
                terms[j],
                contrast_bounds=bounds,
                endpoints=endpoints,
                ranges=ranges,
            ),
        )
        n, d = FRACTION.as_integer_ratio()
        name = f"{j:02}/{key}/{n}-{d}"
        scored, outcomes = local.prior._features(
            fitting, group, target, {name: (FRACTION, fit)}, terms, contrasts, parent
        )
        if name in scored:
            row, info = scored[name]
            if info["eligible"] and info["reversed"]:
                rows[key] = row
        evaluated[pair] = outcomes[name] | {"id": key}
        return evaluated[pair]

    traces, optimizers = optimize(grid["pairs"], design, evaluate)
    arms = {a: describe(v, set(map(tuple, grid["pairs"]))) for a, v in traces.items()}
    folds = {}
    for shift, suffix in enumerate(("a", "b")):
        sel = ids[1 - parity + 2 * shift :: 4]
        conf = ids[1 - parity + 2 * (1 - shift) :: 4]
        selection = [data[k] for k in sel]
        folds[suffix] = {
            "events": {
                "fitting": group["events"],
                "selection": sel,
                "confirmation": conf,
            },
            "scalar": {"selected": "parent", "selected_model": parent["model"]},
        }
        for arm, trace in traces.items():
            options = {r["id"]: rows[r["id"]] for r in trace if r["id"] in rows}
            folds[suffix][arm] = local.prior._choose(
                parent, options, selection, target, group["scale"]
            )
            best = arms[arm]["best_eligible"]
            if best:
                score, _ = local.paths._panel(
                    rows[best["id"]]["model"], selection, target, group["scale"]
                )
                folds[suffix][arm]["best_fitting_selection_nmse"] = score.get(
                    "mean_nmse"
                )
    choice = sealed_write(
        root / "choice.json", {"plan": plan["artifact_sha256"], "folds": folds}
    )
    for fold in folds.values():
        confirmation = [data[k] for k in fold["events"]["confirmation"]]
        for arm in ("scalar", *arms):
            model = fold[arm]["selected_model"]
            score = (
                local.paths._panel(model, confirmation, target, group["scale"])[0]
                if model
                else {}
            )
            fold[arm]["confirmation_nmse"] = score.get("mean_nmse")
    return sealed_write(
        root / "summary.json",
        {
            "status": "complete",
            "plan": plan["artifact_sha256"],
            "choice": choice["artifact_sha256"],
            "design": design,
            "optimizers": optimizers,
            "arms": arms,
            "folds": folds,
            "total_distinct_profiles": len(evaluated),
            "shared_profiles": len(
                {r["id"] for r in traces["grid"]}
                & {r["id"] for r in traces["continuous"]}
            ),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "public", "history", "source", "reference"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--group-name", choices=("even", "odd"), default="even")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    with _lock(args.root):
        value = experiment(**vars(args))
    print(
        json.dumps(
            {k: value.get(k) for k in ("status", "total_distinct_profiles", "choice")}
        )
    )


if __name__ == "__main__":
    main()
