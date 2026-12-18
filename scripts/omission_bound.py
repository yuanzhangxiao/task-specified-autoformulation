"""Training error forced by omitting one external input from every target.

The hypothesis is a shared deterministic causal rollout with no influence of
the driver on any target. A conflict cannot distinguish direct and mediated
effects. Supplied auxiliaries remain available throughout the rollout.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from fractions import Fraction

import numpy as np

from autoformalism.research import discovery_checks as checks
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.structural_error import _down
from autoformalism.search.topology_compatibility import CompleteTrajectory


def _validate(contract: dict, row: CompleteTrajectory, driver: str) -> None:
    """Check declared channels against the layout validated across all events."""
    for role, data in (
        ("targets", row.targets),
        ("external_inputs", row.inputs),
        ("auxiliaries", row.auxiliaries),
        ("fixed_covariates", row.covariates),
    ):
        names = contract.get(role, [])
        if (
            not isinstance(names, list)
            or not all(isinstance(n, str) and n and n != "t" for n in names)
            or sorted(names) != sorted(data)
        ):
            raise ValueError(f"Invalid training channel layout for {role}")
    if not row.targets or not isinstance(driver, str) or driver not in row.inputs:
        raise ValueError("Expected targets and a declared external input")


def _groups(
    rows: list[CompleteTrajectory], driver: str
) -> Iterator[tuple[int, list[CompleteTrajectory]]]:
    """Refine disjoint groups at each knot. Divergent histories never rejoin."""
    initial = defaultdict(list)
    for row in rows:
        readings = row.inputs | row.auxiliaries | row.targets
        key = (
            row.time,
            tuple(sorted(row.covariates.items())),
            tuple(readings[n][0] for n in sorted(readings)),
        )
        initial[key].append(row)
    inputs = sorted(rows[0].inputs.keys() - {driver})
    auxiliaries = sorted(rows[0].auxiliaries)
    for aligned in initial.values():
        groups = [aligned]
        for i in range(1, len(aligned[0].time)):
            refined = []
            for group in groups:
                buckets = defaultdict(list)
                for r in group:
                    key = tuple(r.inputs[n][i] for n in inputs) + tuple(
                        r.auxiliaries[n][i] for n in auxiliaries
                    )
                    buckets[key].append(r)
                for bucket in buckets.values():
                    if len(bucket) > 1:
                        yield i, bucket
                        refined.append(bucket)
            groups = refined
            if not groups:
                break


def assess(contract: dict, train: list[dict], driver: str) -> dict:
    """Bound the post-initial event/target mean, retaining unmatched events."""
    rows = sorted(solver._rows(train, "train"), key=lambda r: r.trajectory_id)
    _validate(contract, rows[0], driver)
    header = {
        "driver": driver,
        "training_only": True,
        "mean_limit": checks.MEAN_LIMIT,
    }
    if contract.get("initialization_mode") not in (
        "common_hidden_preparation",
        "shared_causal_initialization",
        "observed_initial",
    ):
        return header | {
            "status": "unsupported_preparation",
            "training_nmse_lower_bound": None,
            "mean_excluded": False,
            "witnesses": [],
        }

    # Use the fitting scale, including the initial samples, as in structural_error.
    names = sorted(rows[0].targets)
    y = solver._targets(rows, names)
    mag = np.maximum(np.max(abs(y), axis=1), 1e-8)
    sd = np.maximum((y / mag[:, None]).std(axis=1) * mag, 1e-8)
    if not np.isfinite(sd).all():
        raise ValueError("Unresolved training scale")
    scales = dict(zip(names, sd.tolist(), strict=True))
    totals = dict.fromkeys(names, Fraction())
    gaps = dict.fromkeys(names, Fraction())
    witnesses = {}
    for i, group in _groups(rows, driver):
        grid = group[0].time
        for name in names:
            observed = {r.trajectory_id: r.targets[name][i] for r in group}
            if min(observed.values()) == max(observed.values()):
                continue
            values = list(map(Fraction, observed.values()))
            # The common prediction minimizing the group's SSE is its mean.
            sse = sum(x * x for x in values) - sum(values) ** 2 / len(values)
            totals[name] += sse / (len(grid) - 1)
            gap = (max(values) - min(values)) / 2
            if gap > gaps[name]:
                gaps[name] = gap
                witnesses[name] = {
                    "events": list(observed),
                    "target": name,
                    "time": grid[i],
                    "observed": observed,
                    "minimum_max_error": _down(gap),
                }
    scores = {n: totals[n] / (len(rows) * Fraction(scales[n]) ** 2) for n in names}
    bound = sum(scores.values()) / len(names)
    return header | {
        "status": "complete",
        "scales": scales,
        "per_target": {n: _down(v) for n, v in scores.items()},
        "training_nmse_lower_bound": _down(bound),
        "mean_excluded": bound > checks.MEAN_LIMIT,
        "witnesses": [witnesses[n] for n in names if n in witnesses],
    }
