"""Shared training-only hypothesis generator for an unused input.

No task, pathway file, designated input or receiving variable enters nomination.
The same three forms are offered to every eligible equation. A hypothesis must
still be checked against the public mechanisms and fitted before recommendation.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from autoformalism.research import input_contrast_revision as edits
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.fitting_input_support import analyze_support


def schedule_pairs(rows: list[dict], name: str) -> list[dict]:
    """Compare equal starts with only one external schedule changed.

    off/on are the reference/comparison indices used by the contrast scorer.
    Both can be active. Orient by maximum excursion, then event identifier.
    """
    parsed = solver._rows(rows, "train")
    if name not in parsed[0].inputs:
        raise ValueError("Unknown external input")

    def order(row):
        values = row.inputs[name]
        return max(abs(x - values[0]) for x in values), row.trajectory_id

    result = []
    for a, b in combinations(sorted(parsed, key=order), 2):
        if a.time != b.time or a.covariates != b.covariates:
            continue
        if any(a.inputs[k] != b.inputs[k] for k in a.inputs if k != name):
            continue
        first = a.inputs | a.auxiliaries | a.targets
        second = b.inputs | b.auxiliaries | b.targets
        if any(x[0] != second[k][0] for k, x in first.items()):
            continue
        diff = np.flatnonzero(np.subtract(b.inputs[name], a.inputs[name]))
        if not len(diff):
            continue
        result.append(
            {
                "off": a.trajectory_id,
                "on": b.trajectory_id,
                "start": int(diff[0]),
                "changed_auxiliaries": sorted(
                    k for k in a.auxiliaries if a.auxiliaries[k] != b.auxiliaries[k]
                ),
            }
        )
    return result


def inventory(spec: dict, rows: list[dict]) -> dict:
    """Ask Orion's reachability and excitation audit without any required paths."""
    if not rows:
        raise ValueError("Empty fitting subset")
    return analyze_support(
        {
            "targets": sorted(rows[0]["targets"]),
            "external_inputs": sorted(rows[0]["inputs"]),
        },
        spec,
        rows,
    )


def _signal(pairs, rows, target, scale):
    """RMS measured change across pairs before fitted forecasts exist."""
    events = {r["trajectory_id"]: r["targets"][target] for r in rows}
    return float(
        np.mean(
            [
                np.mean(
                    np.square(
                        np.subtract(events[p["on"]], events[p["off"]])[p["start"] :]
                    )
                )
                for p in pairs
            ]
        )
        ** 0.5
        / scale
    )


def nominate(spec: dict, rows: list[dict], *, replay: dict | None = None) -> dict:
    """Propose unfit edits by signal strength, or by unexplained change after fit."""
    support = inventory(spec, rows)
    unused = support["unused_inputs"]
    result = {
        "driver": None,
        "target": None,
        "pairs": [],
        "candidates": [],
        "status": "abstain",
        "support": support,
        "score": "unexplained" if replay is not None else "observed",
    }
    if not unused:
        return result | {"status": "covered", "reason": "all inputs have routes"}
    if len(unused) != 1:
        return result | {"reason": "multiple unused inputs"}
    (driver,) = unused
    pairs = schedule_pairs(rows, driver)
    result.update(driver=driver, pairs=pairs)
    if support["inputs"][driver]["status"] in ("constant", "unexcited"):
        return result | {"reason": "no input variation"}
    if not pairs:
        return result | {"reason": "no matched schedules"}
    starts = {r["inputs"][driver][0] for r in rows}
    if len(starts) != 1:
        return result | {"reason": "no common input start"}
    baseline = float(starts.pop())
    if spec["evidence"].get("transfer"):
        return result | {"reason": "requires a balance-preserving edit"}
    scales = {
        k: max(1e-8, float(np.std(np.concatenate([r["targets"][k] for r in rows]))))
        for k in rows[0]["targets"]
    }
    if replay is not None:
        if replay["reasons"]:
            return result | {"reason": "unreliable parent simulation"}
        if [r["trajectory_id"] for r in replay["curves"]] != [
            r["trajectory_id"] for r in rows
        ]:
            raise ValueError("Different fitting events")
        scales = replay["scales"]
        report = edits.contrasts(pairs, replay["curves"], scales)
        result["targets"] = report
        scores = {
            k: r["error_sd"]
            for k, r in report.items()
            if r["signal_sd"] > edits.POLICY["signal_floor_sd"]
        }
    else:
        signal = {k: _signal(pairs, rows, k, sd) for k, sd in scales.items()}
        scores = {
            k: x for k, x in signal.items() if x > edits.POLICY["signal_floor_sd"]
        }
    if not scores:
        return result | {"reason": "no measurable target response"}
    target = min(scores, key=lambda k: (-scores[k], k))
    graph = spec["graph"]
    equation = target
    coordinate = spec["evidence"].get("coordinate")
    if coordinate and graph["variable_types"][target] == "algebraic":
        if (
            coordinate not in graph["sources"][target]
            or coordinate not in graph["initializers"]
        ):
            raise ValueError("Inconsistent coordinate")
        equation = coordinate
    result.update(target=target, equation=equation, baseline=baseline, scores=scores)
    if replay is not None and edits.adequate(report[target], scales[target]):
        return result | {"reason": "missing route but contrast already explained"}
    if graph["variable_types"][equation] != "differential":
        return result | {"reason": "no differential equation for selected response"}
    names = set(rows[0]["inputs"] | rows[0]["auxiliaries"] | rows[0]["covariates"])
    for form in edits.FORMS:
        child = edits.edit(
            spec, spec["formula"], result | {"status": "revise"}, form, names
        )
        if form != "direct":
            # Midpoint in log rate, as in the matched-contrast fit.
            dt = max(float(np.max(np.diff(r["time"]))) for r in rows)
            span = float(np.median([r["time"][-1] - r["time"][0] for r in rows]))
            rate = child["revision"]["free"][0]
            child["formula"]["parameters"][rate] = -0.5 * float(np.log(dt * span))
        result["candidates"].append(child)
    return result | {"status": "proposed", "reason": "matched input variation"}
