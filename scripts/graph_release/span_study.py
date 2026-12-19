"""Matched whole-span and sparse separation study on stored numerical designs."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash

from . import locks, minimax, separation_study, span, timing

POLICY = {"max_terms": 3, "limit": 7, "nodes": 5000, "attempts": 300}
GROUPS = {
    "development": (0, 20, 1.0),
    "fresh": (20, 60, 1.0),
    "smaller": (20, 60, 0.1),
    "negligible": (20, 60, 0.001),
}
METHODS = {"sparse": minimax.solve, "span": span.solve}


def one(regime: str, index: int, factor: float, reverse: bool) -> dict:
    """Generate outside the clock. Time the complete search and certificate."""
    problem, data = separation_study.generate(regime, index)
    data = replace(data, measured=data.measured * factor)
    results, times = {}, {}
    methods = list(METHODS)
    for name in methods[::-1] if reverse else methods:
        (models, r), times[name] = timing._clock(METHODS[name], problem, data, **POLICY)
        if any(
            not problem.eligible(problem.graph(s)) or not data.valid(s, b)
            for s, b in models.items()
        ):
            raise ArithmeticError("Invalid support or coefficients")
        if min((problem.cost(s) for s in models), default=None) != r["upper"]:
            raise ArithmeticError("Solution and cost differ")
        cuts = r.get("projection", {}).get("necessary", ())
        results[name] = {
            "cost": r["upper"],
            "lower": r["lower"],
            "status": r["status"],
            "fits": r["work"]["fits"],
            "nodes": r["work"]["expanded"],
            "missing": r["unknown_supports"],
            "front": len(cuts),
            "binding": int(bool(cuts)),
        }
    a, b = results["sparse"], results["span"]
    if (
        a["status"] != "incomplete"
        and b["status"] != "incomplete"
        and (a["status"], a["cost"]) != (b["status"], b["cost"])
    ):
        raise ArithmeticError("Conclusive decisions disagree")
    for c, d in [(a, b), (b, a)]:
        if c["cost"] is not None and (
            d["status"] == "infeasible_in_dictionary"
            or (d["lower"] is not None
            and d["lower"] > c["cost"])
        ):
            raise ArithmeticError("Inconsistent cost interval")
    return {"timing": times, "outcomes": results}


def summarize(runs: list[list[dict]]) -> dict:
    """Pair exactly matching instances across order changes and timing passes."""
    first = [v["outcomes"] for v in runs[0]]
    if not first or any(first != [v["outcomes"] for v in trial] for trial in runs):
        raise ValueError("Unmatched outcomes or measurements")
    totals = {}
    for mode in METHODS:
        rows = [r[mode] for r in first]
        totals[mode] = {
            key: sum(v[key] for v in rows)
            for key in ("fits", "nodes", "missing", "front", "binding")
        } | {
            key: sum(v["status"] == key for v in rows)
            for key in ("minimum_cost", "infeasible_in_dictionary", "incomplete")
        }
    totals["instances"] = len(first)
    totals["different_incumbents"] = sum(
        z["span"]["cost"] != z["sparse"]["cost"] for z in first
    )
    totals["seconds"] = timing.aggregate([[v["timing"] for v in r] for r in runs])
    return totals


def identity():
    return {
        "code": locks.revision("span", "span_study", "precision"),
        "timing": timing._program(),
    }


def run(root: Path):
    with _lock(root):
        code = identity()
        plan = locks.pin(
            root, {"settings": POLICY, "groups": GROUPS, "trials": timing.TRIALS}, code
        )
        # Exercise both methods before timing, including on a partial restart.
        one("paired", 0, 1.0, False)
        out = {}
        for key, (start, stop, factor) in GROUPS.items():
            out[key] = {}
            for regime in separation_study.REGIMES:
                runs = []
                for trial in range(timing.TRIALS):
                    rows = []
                    for i in range(start, stop):
                        tag = f"{key}-{regime}-{i:03}-{trial}"
                        rows.append(
                            locks.stage(
                                root,
                                tag,
                                content_hash([plan, tag]),
                                lambda r=regime, j=i, f=factor, t=trial: one(
                                    r, j, f, (t + j) % 2 == 1
                                ),
                            )
                        )
                    runs.append(rows)
                result = summarize(runs)
                out[key][regime] = result
                print(
                    key,
                    regime,
                    *(
                        str(result[m]["fits"])
                        + " / "
                        + str(round(result["seconds"][m]["wall"]["median"], 4))
                        for m in METHODS
                    ),
                    flush=True,
                )
        if identity() != code:
            raise ValueError("Changed during experiment")
        return sealed_write(root / "summary.json", {"plan": plan, "groups": out})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(run(parser.parse_args().root)["artifact_sha256"])
