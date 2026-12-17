"""Challenge a direct external effect by preserving the specified delayed route."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from autoformalism.research import candidate_fitting as fitting
from autoformalism.research import (
    common_construction,
    decay_refit,
    fit_protection,
    indirect_route,
    indirect_search,
    response_area,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.staged_topology import content_hash

PROTOCOL = "protected-indirect-route-2"


def _engine(contract, spec, train, steps):
    support = fitting.analyze_support(contract, spec, train)
    e = fitting._Engine(contract, spec, train, support, 100)
    e.set_resolution(steps)
    return e


def _references(contract: dict, parent: dict, train: list, timing: dict) -> list[dict]:
    """Replay the original, recovery safeguards and timing child on this fold."""
    refs = timing["references"]
    if timing["diagnostic"]["reference_sha256"] != content_hash([refs[0], train]):
        raise ValueError("Different timing fold or reference")
    steps = refs[0]["rk4_substeps"]
    engine = _engine(contract, parent, train, steps)
    reports = [decay_refit.replay(engine, f)[0] for f in refs]
    child = _engine(contract, timing["proposal"]["spec"], train, steps)
    reference, curves = decay_refit.replay(child, timing["report"]["fit"])
    if (
        reference != timing["report"]
        or curves != timing["curves"]
        or reference["reasons"]
        or {p["target"] for p in timing["comparisons"]} != set(child.names)
        or any(fit_protection.violations(a, reference) for a in reports)
        or _pairs(reference, timing["conflict"]) != timing["comparisons"]
    ):
        raise ValueError("Timing trial no longer matches its protected replay")
    return [*reports, reference]


def _pairs(report, contrast):
    return [
        p
        for p in report["contrasts"]["pairs"]
        if all(p[k] == contrast[k] for k in ("driver", "on", "off", "start"))
    ]


def path_check(
    e, edit: dict, params: dict, pair: dict, *, area: response_area.Area | None = None
) -> dict:
    """Clamp only the external driver, then repeat with its delayed loss removed.

    This tests the causal route inside the fitted equations. The public
    observation task may provide no measurements of the loss itself.
    """
    signal, stock, loss = edit["target"], edit["downstream"], edit["readout"]
    active = next(r for r in e.train if r["trajectory_id"] == pair["on"])
    driver = edit["driver"]
    clamp = active | {
        "inputs": active["inputs"] | {driver: [0.0] * len(active["time"])}
    }
    parsed = solver._rows([clamp], "train")[0]
    checks = []
    index = {r.trajectory_id: i for i, r in enumerate(e.rows)}
    for steps in solver.replay_grid(e.substeps):
        model = solver._Rollout(e.graph, e.formula, [signal, stock, loss], steps)
        records = [model.record(r) for r in e.rows]
        values = model.run(records, e.vector(params))
        baseline = model.run([model.record(parsed)], e.vector(params))[0][0]
        i = index[pair["on"]]
        effect = values[i][0] - baseline
        cut = e.vector(params | {edit["readout_gain"]: 0.0})
        on, off = model.run([records[i], model.record(parsed)], cut)
        blocked = on[0] - off[0]
        low = min(float(y[2].min()) for y, _ in values)
        action = min(
            float(x[model.states.index(edit["memory"])].min()) for _, x in values
        )
        strength = float(np.max(abs(effect[1])))
        residual = float(np.max(abs(blocked[1])))
        unchanged = bool(np.array_equal(effect[0], blocked[0]))
        checks.append(
            {
                "steps": steps,
                "stock_response": strength,
                "stock_response_after_cut": residual,
                "upstream_unchanged": unchanged,
                "minimum_loss": low,
                "minimum_memory": action,
                "passed": bool(
                    unchanged
                    and min(low, action) >= -1e-10
                    and residual <= 1e-10 * e.scales[stock]
                    and strength > POLICY["signal_floor_sd"] * e.scales[stock]
                    and np.max(abs(effect[0]))
                    > POLICY["signal_floor_sd"] * e.scales[signal]
                ),
            }
        )
        if area is not None:
            # Compare the two real events. The input clamp above is a separate
            # intervention on the model and has no observed response of its own.
            other = values[index[pair["off"]]][0]
            checks[-1]["area"] = area.measure(values[i][0][0] - other[0])
    return {"checks": checks, "passed": all(x["passed"] for x in checks)}


def _evaluate(e, edit, anchors, timing, shot, label, *, area=None):
    """Check the original thresholds even for a soft search or an early stop."""
    params = shot.get("parameters")
    record = {"arm": label, "search": shot, "status": "unresolved"}
    if params is None:
        if shot.get("status") == "excluded":
            return record | {"status": "excluded"}
        return record
    replay = e.replay({"parameters": params})
    if replay is None:
        return record | {"reason": "independent replay failed"}
    fit, data = replay
    report = fitting._describe(e, fit, data)
    pair = timing["conflict"]
    checks = _pairs(report, pair)
    lost = [fit_protection.violations(a, report) for a in anchors]
    if area is None:
        area, _ = response_area.prepare(e, timing, edit["downstream"])
    route = path_check(e, edit, params, pair, area=area)
    rows = {r["trajectory_id"]: r for r in data["curves"]}
    metrics = {}
    for item in checks:
        key = item["target"]
        start = pair["start"]
        on, off = rows[pair["on"]], rows[pair["off"]]
        diff = np.subtract(on["predicted"][key], off["predicted"][key])
        metrics[key] = {
            "waveform": item["rmse"] / item["rms"],
            "peak": abs(item["predicted"] / item["observed"] - 1),
            "observed_time": item["peak_time"],
            "observed": item["observed"],
            "at_observed_time": item["predicted"],
            "predicted_time": on["time"][start + int(np.argmax(abs(diff[start:])))],
        }
    other = [r for r in timing["curves"] if r["trajectory_id"] != pair["on"]]
    changed = [r["trajectory_id"] for r in other if rows[r["trajectory_id"]] != r]
    fixed = all(
        rows[r["trajectory_id"]]["predicted"][edit["target"]]
        == r["predicted"][edit["target"]]
        for r in timing["curves"]
    )
    passed = (
        not any(lost)
        and not report["reasons"]
        and route["passed"]
        and set(metrics) == set(e.names)
        and all(p["adequate"] for p in checks)
        and (label not in {"removed", "timing_only", "protected_timing"} or not changed)
        and (label not in {"removed", "disposal", "downstream"} or fixed)
    )
    areas = [r["area"] for r in route["checks"] if "area" in r]
    preserved = bool(areas) and all(a["preserved"] for a in areas)
    return record | {
        "status": "review_child" if passed and preserved else "declined",
        "original_checks_passed": passed,
        "area_preserved": preserved,
        "area": areas[-1] if areas else None,
        "response": metrics,
        "lost": lost,
        "path": route,
        "reasons": report["reasons"],
        "nmse": report["nmse"],
        "per_target": report["per_target"],
        "events": report["events"],
        "grid_gap": report["grid_gap"],
        "changed_other_events": changed,
        "upstream_fixed": fixed,
        "fit": fit,
        "curves_sha256": content_hash(data["curves"]),
        "input_time": math.exp(-params[timing["proposal"]["rate_parameter"]]),
        "memory_time": edit["rate_scale"] * math.exp(-params[edit["rate_parameter"]]),
    }


def _attempts(e, edit: dict, anchors: list, timing: dict, area: response_area.Area):
    """Separate pruning, a one-rate grid, and local solves from two starts."""
    upstream = timing["proposal"]
    p = edit["parameters"]
    yield "removed", {"parameters": p}
    seeds = indirect_search.rate_grid(e, edit, upstream, timing["conflict"], anchors)
    for entry in seeds:
        yield "timing_only", entry
    for entry in indirect_search.rate_grid(
        e, edit, upstream, timing["conflict"], anchors, area=area
    ):
        yield "protected_timing", entry
    # This is an optimizer seed only. Qualification still needs full replay.
    warm = next((x["parameters"] for x in seeds if x["status"] == "fitted"), p)
    for label, active in indirect_search.coordinates(edit, upstream):
        rate = edit["rate_parameter"]
        starts = [warm if label == "joint" else p, p | {rate: p[rate] - math.log(2)}]
        # Only the joint block can change the upstream signal. Use identical
        # starts, coordinates and budgets in the protected and control fits.
        arms = [(label, None)]
        if label == "joint":
            arms += [
                ("protected_joint", area),
                ("ceiling_joint", replace(area, limit=response_area.CEILING)),
                ("amplitude_joint", area),
                ("amplitude_ceiling", replace(area, limit=response_area.CEILING)),
            ]
        for arm, guard in arms:
            method = (
                indirect_search.AmplitudeSearch
                if arm.startswith("amplitude_")
                else indirect_search.RouteSearch
            )
            search = method(e, active, anchors, timing["comparisons"], area=guard)
            search.restrict(edit, upstream)
            for j, start in enumerate(starts):
                yield (
                    arm,
                    search.run(start)
                    | {
                        "start": j,
                        "starting_parameters": start,
                        "active": active,
                        "area_limit": guard.limit if guard else None,
                    },
                )


def run(contract: dict, parent: dict, train: list, timing: dict) -> dict:
    """Automatically try one strictly mediated graph after a protected timing edit."""
    output = {
        "protocol": PROTOCOL,
        "training_only": True,
        "promoted": False,
        "status": "unsupported",
        "timing_sha256": content_hash(timing),
        "trials": [],
    }
    if timing["training_only"] is not True or timing["promoted"] is not False:
        raise ValueError("Expected an unpromoted training timing trial")
    if (
        timing["status"] != "review_child"
        or not contract.get("removal")
        or len(contract["targets"]) != 2
    ):
        return output
    pair = timing["conflict"]
    edit = indirect_route.propose(
        contract,
        timing["proposal"]["spec"],
        driver=pair["driver"],
        target=pair["target"],
        parameters=timing["report"]["fit"]["parameters"],
    )
    if edit is None or any(
        p["changed_auxiliaries"] or not p["adequate"] for p in timing["comparisons"]
    ):
        return output
    anchors = _references(contract, parent, train, timing)
    spec = edit["spec"]
    pre = common_construction.preflight(contract, spec, train)
    support = fitting.analyze_support(contract, spec, train)
    if pre["reasons"] or support["missing"] or support["missing_inputs"]:
        return output | {
            "status": "declined",
            "reason": "indirect route failed preflight",
        }
    output.update(
        edit=edit,
        structural_error=fitting._diagnose(contract, spec, train),
        status="declined",
        reference_nmse=[a["nmse"] for a in anchors],
    )
    engine = _engine(contract, spec, train, anchors[-1]["fit"]["rk4_substeps"])
    if not all(edit["parameters"][edit[k]] for k in ("loss_gain", "readout_gain")):
        return output | {"reason": "inactive delayed contribution"}
    free = {name for name, flag in zip(engine.keys, engine.free, strict=True) if flag}
    blocks = indirect_search.coordinates(edit, timing["proposal"])
    if any(set(names) - free for _, names in blocks):
        return output | {"reason": "frozen route parameter"}
    if [r.trajectory_id for r in engine.rows if any(r.inputs[pair["driver"]])] != [
        pair["on"]
    ]:
        raise ValueError("Indirect route requires one isolated input event")
    area, output["area_policy"] = response_area.prepare(
        engine, timing, edit["downstream"]
    )
    if area is None:
        return output | {
            "status": "unresolved",
            "reason": output["area_policy"]["status"],
        }
    for label, shot in _attempts(engine, edit, anchors, timing, area):
        try:
            record = _evaluate(engine, edit, anchors, timing, shot, label, area=area)
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            record = {
                "arm": label,
                "search": shot,
                "status": "unresolved",
                "reason": str(exc)[:160],
            }
        output["trials"].append(record)
        if record["status"] == "review_child":
            output["status"] = "review_child"
    return output


def summary(result: dict) -> dict:
    """Keep every alternative, including solver failures, out of model selection."""
    if (
        result["protocol"] != PROTOCOL
        or result["training_only"] is not True
        or result["promoted"] is not False
    ):
        raise ValueError("Invalid indirect trial receipt")
    rows = []
    for attempt in result["trials"]:
        rows.append(
            {
                k: attempt[k]
                for k in (
                    "arm",
                    "status",
                    "nmse",
                    "input_time",
                    "memory_time",
                    "response",
                    "changed_other_events",
                    "lost",
                    "original_checks_passed",
                    "area",
                    "area_preserved",
                )
                if k in attempt
            }
            | {
                "stop": attempt["search"].get("stop"),
                "terminal_matches": attempt["search"].get("terminal_matches"),
                "amplitude_bound": attempt["search"].get("amplitude_bound"),
                "reason": attempt.get("reason", attempt["search"].get("reason")),
            }
        )
    grid = [t for t in rows if t["arm"] == "protected_timing"]
    excluded = len(grid) == 9 and all(t["status"] == "excluded" for t in grid)
    flagged = sorted(
        {
            t["arm"]
            for t in rows
            if t.get("original_checks_passed") and not t["area_preserved"]
        }
    )
    passing = sorted({t["arm"] for t in rows if t["status"] == "review_child"})
    policy = result.get("area_policy")
    feedback = None
    if policy and policy["status"] == "protected":
        action = "continue_numerical_review"
        if passing:
            action = "review_preserved_response"
        elif excluded:
            action = "investigate_delayed_transfer"
        feedback = {
            "protect": policy["target"],
            "evaluate_at": policy["end_time"],
            "downstream": policy["downstream"],
            "action": action,
            "fixed_downstream_grid_excluded": excluded,
            "joint_infeasibility_proved": False,
            "treated_events": 1,
        }
    return {
        "result_sha256": content_hash(result),
        "status": result["status"],
        "promoted": False,
        "attempts": rows,
        "area_policy": policy,
        "reason": result.get("reason"),
        "feedback": feedback,
        "compensating_arms": flagged,
        "passing_arms": passing,
    }
