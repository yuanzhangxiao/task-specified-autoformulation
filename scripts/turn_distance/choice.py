"""Compare completed estimates before reading the requested input histories."""

from __future__ import annotations

from math import isfinite
from statistics import fmean, stdev

from autoformalism.research.integrated_forecast import inputs
from scripts.closed_response import dynamics, search
from scripts.graph_choice import selection
from scripts.shape_response import criteria

from .distance import by_event


def shortlist(trials: dict) -> list[str]:
    """Reproduce the compact experiment's original one-SE eligibility set."""
    best = search.select(trials, method="loss_only")
    if not best:
        return []
    fit = trials[best]["metrics"]
    loss = fit["losses"]
    cap = fit["nmse"] + (stdev(loss) / len(loss) ** 0.5 if len(loss) > 1 else 0.0)
    return sorted(
        k
        for k, v in trials.items()
        if v.get("audit", {}).get("eligible")
        and not v["metrics"]["domains"]
        and v["metrics"]["nmse"] <= cap
    )


def blocks(summary: dict, turns: dict, driver: str) -> dict[str, float]:
    """Average targets and active schedules equally. Treat other inputs separately."""
    active = [
        pair
        for pair in summary["changes"]
        if pair["driver"] != driver and pair["informative"]
    ]
    out = {
        "level": summary["nmse"],
        "shape": fmean(fmean(v.values()) for v in turns.values()),
    }
    for signal in sorted({v["driver"] for v in active}):
        out["response:" + signal] = fmean(
            v["relative_rmse"] ** 2 for v in active if v["driver"] == signal
        )
    return out


def protects(before: dict, after: dict, driver: str) -> tuple[list, list]:
    """Each fitting pair and each active schedule keeps its earlier successes."""
    check = selection.compare(before, after, driver)
    left, right = [stage["pulses"]["features"] for stage in (before, after)]
    if left.keys() != right.keys() or any(
        left[i].keys() != right[i].keys() for i in left
    ):
        raise ValueError("Different active schedules")
    lost = [
        [i, y]
        for i in left
        for y in left[i]
        if not left[i][y]["error"] and right[i][y]["error"]
    ]
    return check["lost"], lost


def dominates(x: dict, y: dict) -> bool:
    return all(x[k] <= y[k] for k in x) and any(x[k] < y[k] for k in x)


def order(original: str, records: dict) -> dict:
    """Keep every nondominated model alongside a unique conservative selection."""
    pool = {
        k: r["blocks"]
        for k, r in records.items()
        if not r["lost_pairs"] and not r["lost_peaks"]
    }
    if original not in pool:
        raise ValueError("Prior failed self-comparison")
    base = pool[original]
    if any(
        x.keys() != base.keys() or any(not isfinite(v) or v < 0.0 for v in x.values())
        for x in pool.values()
    ):
        raise ValueError("Incompatible losses")

    def rank(k):
        ratios = [r / base[i] for i, r in pool[k].items() if base[i] > 0]
        return (max(ratios, default=1.0), sum(ratios), records[k]["size"], k)

    better = [k for k, r in pool.items() if dominates(r, base)]
    efficient = sorted(
        k for k in pool if not any(dominates(v, pool[k]) for v in pool.values())
    )
    choices = {"prior": original, "pareto": min(better, key=rank, default=original)}
    for block in ["level", "shape"]:
        choices[block] = min(
            pool, key=lambda k: (pool[k][block], records[k]["size"], k)
        )
    return {"choices": choices, "admissible": sorted(pool), "frontier": efficient}


def compare(fitted: dict, rows: list[dict]) -> dict:
    """Reproduce fitting checks at the parameter estimates exactly as supplied."""
    c = fitted["contract"]
    driver = c["driver"]["driver"]
    trials = fitted["trials"]
    original = fitted["choices"]["protected"]
    if original != search.select(trials) or not original:
        raise ValueError("Could not reproduce compact parent")
    designs = [inputs(r) for r in rows]
    records = {}
    allowed = shortlist(trials)
    if original not in allowed:
        raise ValueError("Original choice absent from the shortlist")
    baseline = None
    for k in [original, *[p for p in allowed if p != original]]:
        fit = trials[k]
        model = fit["model"]
        curves = dynamics.simulate(model, designs)
        stage = criteria.stage(rows, curves, c["scales"], c["driver"], c["domains"])
        if stage["domains"] or any(
            fit["metrics"][m] != v for m, v in criteria.report(stage).items()
        ):
            raise ValueError("Changed fitting replay")
        if k == original:
            baseline = stage
        lost_pairs, lost_peaks = protects(baseline, stage, driver)
        turns = by_event(c, rows, curves)
        g = model["graph"]
        records[k] = {
            "size": dynamics.dimensions(g) + len(dynamics.names(g)),
            "lost_pairs": lost_pairs,
            "lost_peaks": lost_peaks,
            "blocks": blocks(stage, turns, driver),
            "turns": turns,
        }
    selection_record = order(original, records)
    used = set(selection_record["choices"].values()) | set(selection_record["frontier"])
    return {
        **selection_record,
        "records": records,
        "checks": {},
        "contract": c,
        "scientific_assessment": "unresolved",
        "trials": {k: trials[k] for k in sorted(used)},
    }
