"""Post-release cross-check of equality classes and measured training contrasts.

Recount with literal history tuples and a pairwise variance identity. Never
sum separate driver witnesses. This module is not imported in discovery.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from math import fsum, isclose

from autoformalism.research.integrated_forecast import inputs
from scripts.function_revision import deploy


def lower_bound(rows: list[dict], names: dict, variance: dict, scope: dict) -> float:
    """One target at a time, partition cells, then average by event and output."""
    if (
        not rows
        or not variance
        or {names[y] for y in scope} != set(variance)
        or len(scope) != len(variance)
    ):
        raise ValueError("Incomplete target roster")
    contributions = []
    for target, graph in scope.items():
        name = names[target]
        driver_names = [names[source] for source in graph["supplied"]]
        groups = defaultdict(list)
        for row in rows:
            x = row["inputs"] | row["auxiliaries"]
            y = row["targets"]
            ticks = row["time"]
            fixed = row["covariates"]
            start = tuple(y[k][0] for k in sorted(variance))
            fixed_values = tuple(sorted(fixed.items()))
            weight = 1.0 / (len(rows) * len(variance) * (len(ticks) - 1))
            for k in range(1, len(ticks)):
                prefix = tuple(
                    tuple(x[c][: k + 1]) for c in driver_names if c not in fixed
                )
                key = (start, fixed_values, tuple(ticks[: k + 1]), prefix)
                groups[key].append((weight, y[name][k]))
        for group in groups.values():
            if len(group) < 2:
                continue
            # sum_i w_i (y_i - y_bar)^2 = sum_{i<j} w_i w_j (y_i-y_j)^2 / sum_i w_i
            total = fsum(w for w, _ in group)
            value = fsum(
                a * b * (u - v) ** 2 for (a, u), (b, v) in combinations(group, 2)
            )
            contributions.append(value / total / variance[name])
    return fsum(contributions)


def check(
    t, detail: dict, observed: list[dict], scales: dict, forecast_error: float
) -> dict:
    """Apply the same necessary equality to a released set of commands only now."""
    bound = detail.get("bound") or {}
    if bound.get("status") != "checked":
        return {}
    scope = bound["by_target"]
    names = t.brief.keys
    train = lower_bound(t.rows, names, scales, scope)
    new = lower_bound(observed, names, scales, scope)
    if not isclose(train, bound["bound"], rel_tol=2e-11, abs_tol=5e-14):
        raise ValueError("Reconstructed training bound differs")
    if train > detail["retained_loss"] + 1e-8 or new > forecast_error + 1e-8:
        raise ValueError("A score is below a necessary equality floor")
    return {"training": train, "released": new}


def matched_pair(t, witness: dict, alternatives: dict) -> dict:
    """Show a registered training gap picked without using a forecast."""
    pair = witness["largest"]
    target = t.brief.keys[witness["target"]]
    source = t.brief.keys[witness["source"]]
    rows = [t.rows[pair[k]] for k in ("low_index", "high_index")]
    n = pair["sample"] + 1
    if (
        rows[0]["time"][:n] != rows[1]["time"][:n]
        or n < 2
        or rows[0]["time"][n - 1] != pair["time"]
    ):
        raise ValueError("Unmatched training clock")
    # If the two clocks agree after the witness as well, show the full traces.
    end = len(rows[0]["time"]) if rows[0]["time"] == rows[1]["time"] else n
    requests = [inputs(r) for r in rows]
    drivers = [q["inputs"] | q["auxiliaries"] for q in requests]
    if (
        requests[0]["initial"] != requests[1]["initial"]
        or requests[0]["covariates"] != requests[1]["covariates"]
        or any(
            drivers[0][c][:n] != drivers[1][c][:n] for c in drivers[0] if c != source
        )
        or drivers[0][source][:n] == drivers[1][source][:n]
    ):
        raise ValueError("Not a single separated driver")
    forecasts = {}
    for label, model in alternatives.items():
        issued = [deploy.answer(t, model, q) for q in requests]
        forecasts[label] = {
            "fallback": any(a["curve"]["fallback"] for a in issued),
            "series": [a["curve"]["targets"][target][:end] for a in issued],
        }
    actual = [r["targets"][target][:end] for r in rows]
    if [v[n - 1] for v in actual] != [pair["low"], pair["high"]]:
        raise ValueError("Lost the registered training pair")
    return {
        "source": source,
        "target": target,
        "gap": pair["gap_sd"],
        "sample": n - 1,
        "ids": [r["trajectory_id"] for r in rows],
        "time": rows[0]["time"][:end],
        "inputs": [r[source][:end] for r in drivers],
        "actual": actual,
        "predicted": forecasts,
    }
