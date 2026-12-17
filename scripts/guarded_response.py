"""Use two restricted solves to screen a timing hypothesis before full refits.

Only a mandatory, informative, isolated nonzero schedule can trigger this
diagnostic. Matched signals can differ, so no claim of causal isolation follows.
Every proposed warm start still goes through the normal all-coefficient fitter.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.research import candidate_fitting as fit
from autoformalism.research import (
    fit_protection,
    guarded_fit,
    integrated_recovery,
    response_shape,
    response_timescale,
)
from autoformalism.staged_topology import content_hash
from scripts import audit_joint_response as control
from scripts.run_public_cstr_discovery import checkpoint


def _replay(engine, params, pair):
    out = engine.replay({"parameters": params})
    if out is None:
        return None
    report = fit._describe(engine, *out)
    curves = out[1]["curves"]
    detail = response_shape.assess(report, curves)
    match = [
        p
        for p in detail["pairs"]
        if all(p[k] == pair[k] for k in ("on", "off", "driver", "target"))
    ]
    if len(match) != 1:
        return None
    return {
        "report": report,
        "shape": match[0],
        "other": content_hash(
            [r["predicted"] for r in curves if r["trajectory_id"] != pair["on"]]
        ),
    }


def _engine(c, spec, train, seed, steps):
    support = fit.analyze_support(c, spec, train)
    e = fit._Engine(c, spec, train, support, seed)
    e.set_resolution(steps)
    return e


def _solve(e, ref, anchor, start, active, rare, budget):
    """Use the original protected loss plus phase-balanced residuals."""
    if not set(active) <= set(np.array(e.keys)[e.free]):
        raise ValueError("Attempted to vary inactive coordinates")
    e.free = np.array([n in active for n in e.keys])
    e.start = e.vector(anchor)
    reference = ref | {"fit": ref["fit"] | {"parameters": anchor}}
    search = fit_protection.ProtectedSearch(
        e, reference, rare, budget, shape=response_shape.operator(e, ref)
    )
    baseline = np.array(
        [ref["events"][row.trajectory_id][n] for n in e.names for row in e.rows]
    )
    caps = search.caps[: len(baseline)]
    caps -= control.RESERVE * np.maximum(caps - baseline, 0)
    shot = guarded_fit.solve(search, reference, rare, start)
    remaining = budget - shot["calls"]
    if remaining < 6 or not shot["terminal_matches"] or shot["interval"]["reasons"]:
        return shot
    evaluation = e.replay({"parameters": shot["parameters"]})
    if evaluation is None or not fit._describe(e, *evaluation)["contrasts"]["failures"]:
        return shot
    # A small mean loss can still miss a required peak. Try the existing
    # waveform and peak limits directly without spending a fresh allowance.
    search.limit = remaining
    search.contrasts += tuple(window[:4] for window in search.pairs)
    constrained = guarded_fit.solve(search, reference, rare, shot["parameters"])
    use = constrained["terminal_matches"] and not constrained["interval"]["reasons"]
    return (constrained if use else shot) | {
        "prior": shot,
        "feasibility": constrained,
        "used_feasibility": use,
        "calls": shot["calls"] + constrained["calls"],
        "jacobians": shot["jacobians"] + constrained["jacobians"],
    }


def _arm(directory, engines, refs, anchors, pair, gains, active, anchor, rare, budget):
    starts = [anchor, anchor | dict.fromkeys(gains, 0.0)]
    if starts[0] == starts[1]:
        return {"status": "coincident starts", "search_calls": 0}
    e = engines[0]
    name = (
        "split"
        if (e.spec.get("revision") or {}).get("form") == "response_timescale"
        else "same"
    )
    key = content_hash(
        [
            "phase-constraints-1",
            e.contract,
            e.train,
            e.spec,
            refs[0]["report"],
            starts,
            active,
            rare,
            budget,
        ]
    )
    attempts = []
    for i, start in enumerate(starts):
        shot = checkpoint(
            directory,
            f"{name}-{i}",
            content_hash([key, i]),
            lambda start=start: _solve(
                e, refs[0]["report"], anchor, start, active, rare, budget
            ),
        )
        point = shot["parameters"]
        record = {
            "start": i,
            "shot": shot,
            "terminal_matches": shot["terminal_matches"],
            "objective": shot["feature_mse"],
            "violations": [],
            "replays": [],
        }
        attempts.append(record)
        if point is None:
            record["violations"].append("no feasible checkpoint")
            continue
        record["violations"].extend(shot["interval"]["reasons"])
        if name == "split" and not response_timescale.active(e.spec, point):
            record["violations"].append("inactive timescale")
        for model, ref, base in zip(engines, refs, anchors, strict=True):
            trial = _replay(model, point, pair)
            if trial is None:
                record["violations"].append("failed replay")
                break
            report = trial["report"]
            problems = fit_protection.violations(ref["report"], report)
            problems.extend(fit_protection.lost_responses(base["report"], report))
            if trial["other"] != base["other"]:
                problems.append("off-event forecasts changed")
            record["violations"].extend(problems)
            record["replays"].append(
                {
                    "steps": model.substeps,
                    "nmse": report["nmse"],
                    "shape": trial["shape"],
                    "events": report["events"],
                    "reasons": report["reasons"],
                }
            )
            record.update(report=True, training_nmse=report["nmse"])
    settled = fit._agreement(attempts, 2)
    return {
        "status": "settled" if settled else "unresolved",
        "active": active,
        "search_calls": sum(r["shot"]["calls"] for r in attempts),
        "starts": attempts,
        "adequate": settled
        and all(r["shape"]["adequate"] for a in attempts for r in a["replays"]),
    }


def _warm(spec, arm):
    best = min(arm["starts"], key=lambda a: (a["objective"], a["start"]))
    return spec | {
        "formula": spec["formula"] | {"parameters": best["shot"]["parameters"]}
    }


def investigate(
    directory: Path, packet: dict, spec: dict, parent: dict, budget: int
) -> dict | None:
    """Return a sealed-menu input or abstain. No omitted targets are available."""
    if not parent.get("fit"):
        return None
    c, train = packet["contract"], packet["train"]
    if parent["input_sha256"] != content_hash(
        [{"required_inputs": [], **c}, spec, train]
    ):
        raise ValueError("Different parent or training complement")
    report = integrated_recovery._selected(parent)
    pair = report["contrasts"]["strongest_rare_mismatch"]
    if not pair or c.get("balance") or spec["evidence"].get("transfer"):
        return None
    driver = pair["driver"]
    if [r["trajectory_id"] for r in train if any(r["inputs"][driver])] != [pair["on"]]:
        return None
    params = parent["fit"]["parameters"]
    try:
        block = control.coordinates(
            spec["formula"], driver, pair["target"], c.get("directions", [])
        )
        anchor = control._anchor(
            params, spec["formula"]["parameters"], block["orientation"]
        )
    except ValueError:
        return None
    if set(block["gains"] + list(block["orientation"])).intersection(
        parent["support"]["fixed"]
    ):
        return None
    steps = max(4, parent["fit"]["rk4_substeps"])
    grids = (steps, 2 * steps)
    engines = [_engine(c, spec, train, parent["seed"], n) for n in grids]
    refs = [_replay(e, params, pair) for e in engines]
    anchors = [_replay(e, anchor, pair) for e in engines]
    if not all(refs + anchors) or any(
        fit_protection.violations(r["report"], a["report"])
        for r, a in zip(refs, anchors, strict=True)
    ):
        return None
    if any(guarded_fit.check(engines[0], p)["reasons"] for p in (params, anchor)):
        return None
    gains = block["gains"]
    rare = parent["support"]["rare_events"]
    same = _arm(
        directory, engines, refs, anchors, pair, gains, gains, anchor, rare, budget
    )
    menu = {
        "kind": "response",
        "comparison": pair,
        "reason": "same-equation search unresolved",
        "proposals": [],
        "search_calls": same["search_calls"],
        "arms": {"same": same},
        "original": refs[-1]["shape"],
        "orientation": anchors[-1]["shape"],
        "anchor_changes": {k: v for k, v in anchor.items() if params[k] != v},
        "parent_agreement": parent["numerical_agreement"],
        "causal_attribution": False,
    }
    if same["status"] != "settled":
        return menu
    warm = _warm(spec, same)
    menu["proposals"].append({"name": "refit", "spec": warm})
    if same["adequate"]:
        return menu | {"reason": "confirm recovered gains"}
    if not all(
        r["shape"]["rise_and_slow_recovery"]
        for a in same["starts"]
        for r in a["replays"]
    ):
        return menu | {"reason": "no repeated rise and recovery mismatch"}
    child = response_timescale.propose(
        c, spec, train, warm["formula"]["parameters"], pair
    )
    if not child or fit.common_construction.preflight(c, child, train)["reasons"]:
        return menu | {"reason": "no eligible separate timescale"}
    rate = child["revision"]["rate_parameter"]
    engines = [_engine(c, child, train, parent["seed"], n) for n in grids]
    split = _arm(
        directory,
        engines,
        refs,
        anchors,
        pair,
        gains,
        [*gains, rate],
        child["formula"]["parameters"],
        rare,
        budget,
    )
    menu["arms"]["split"] = split
    menu["search_calls"] += split["search_calls"]
    if split.get("adequate"):
        menu["proposals"].append({"name": "separate_rate", "spec": _warm(child, split)})
        return menu | {"reason": "confirm independent timing against unchanged refit"}
    return menu | {"reason": "separate response rate unconfirmed"}
