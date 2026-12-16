"""Challenge a direct external effect by preserving the specified delayed route."""

from __future__ import annotations

import math

import numpy as np

from autoformalism.research import candidate_fitting as fitting
from autoformalism.research import (
    common_construction,
    decay_refit,
    fit_protection,
    indirect_route,
    indirect_search,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.staged_topology import content_hash

PROTOCOL = "protected-indirect-route-1"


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


def path_check(e, edit: dict, params: dict, pair: dict) -> dict:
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
    for steps in solver.replay_grid(e.substeps):
        model = solver._Rollout(e.graph, e.formula, [signal, stock, loss], steps)
        records = [model.record(r) for r in e.rows]
        values = model.run(records, e.vector(params))
        baseline = model.run([model.record(parsed)], e.vector(params))[0][0]
        i = next(i for i, r in enumerate(e.rows) if r.trajectory_id == pair["on"])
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
    return {"checks": checks, "passed": all(x["passed"] for x in checks)}


def _evaluate(e, edit, anchors, timing, shot, label):
    """Check the original thresholds even for a soft search or an early stop."""
    params = shot.get("parameters")
    record = {"arm": label, "search": shot, "status": "unresolved"}
    if params is None:
        return record
    replay = e.replay({"parameters": params})
    if replay is None:
        return record | {"reason": "independent replay failed"}
    fit, data = replay
    report = fitting._describe(e, fit, data)
    pair = timing["conflict"]
    checks = _pairs(report, pair)
    lost = [fit_protection.violations(a, report) for a in anchors]
    route = path_check(e, edit, params, pair)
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
        and (label not in {"removed", "timing_only"} or not changed)
        and (label not in {"removed", "disposal", "downstream"} or fixed)
    )
    return record | {
        "status": "review_child" if passed else "declined",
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


def _attempts(e, edit: dict, anchors: list, timing: dict):
    """Separate pruning, a one-rate grid, and local solves from two starts."""
    upstream = timing["proposal"]
    p = edit["parameters"]
    yield "removed", {"parameters": p}
    seeds = indirect_search.rate_grid(e, edit, upstream, timing["conflict"], anchors)
    for entry in seeds:
        yield "timing_only", entry
    # This is an optimizer seed only. Qualification still needs full replay.
    warm = next((x["parameters"] for x in seeds if x["status"] == "fitted"), p)
    for label, active in indirect_search.coordinates(edit, upstream):
        search = indirect_search.RouteSearch(e, active, anchors, timing["comparisons"])
        search.restrict(edit, upstream)
        rate = edit["rate_parameter"]
        for j, start in enumerate(
            [warm if label == "joint" else p, p | {rate: p[rate] - math.log(2)}]
        ):
            yield (
                label,
                search.run(start)
                | {"start": j, "starting_parameters": start, "active": active},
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
    for label, shot in _attempts(engine, edit, anchors, timing):
        try:
            record = _evaluate(engine, edit, anchors, timing, shot, label)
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
                )
                if k in attempt
            }
            | {
                "stop": attempt["search"].get("stop"),
                "terminal_matches": attempt["search"].get("terminal_matches"),
            }
        )
    return {
        "result_sha256": content_hash(result),
        "status": result["status"],
        "promoted": False,
        "attempts": rows,
        "passing_arms": sorted(
            {t["arm"] for t in rows if t["status"] == "review_child"}
        ),
    }
