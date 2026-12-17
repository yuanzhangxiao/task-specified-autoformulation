"""Bounded training-only recovery of one weak required intervention response.

The restricted solves nominate a warm start for a separate all-coefficient
check. They can never establish numerical agreement for the original fit.
"""

from __future__ import annotations

import ast
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import (
    candidate_fitting as fitting,
)
from autoformalism.research import (
    fit_protection,
    integrated_recovery,
    integrated_roster,
    joint_construction,
)
from autoformalism.research import (
    input_contrast_revision as edits,
)
from autoformalism.staged_topology import content_hash
from scripts import audit_joint_response as control
from scripts.run_public_cstr_discovery import checkpoint

POLICY = {
    "scope": "strongest informative failed mandatory schedule contrast per parent",
    "order": ["unchanged", *edits.FORMS],
    "starts": 2,
    "calls": control.BUDGET,
    "steps": [4, 8],
    "timescale": "one largest interval to median observation span",
    "selection": ["relative_rmse", "nmse", "parameters", "name"],
}


def _direct(formula: dict, target: str, gains: list) -> list[str]:
    """The grammar audit already established that these gains have one use."""
    terms = RestrictedParser().parse(formula["equations"][target], location=target)
    return sorted(terms.symbols.intersection(gains))


def _without_direct(spec: dict, key: str, target: str, driver: str) -> dict:
    """Remove one audited top-level linear summand for the filter-only arm."""
    out = deepcopy(spec)
    formula = out["formula"]
    parser = RestrictedParser()
    tree = parser.parse(formula["equations"][target], location=target).tree.body
    rest = [
        term
        for term in control._summands(tree)
        if not (
            isinstance(term, ast.BinOp)
            and isinstance(term.left, ast.Name)
            and term.left.id == key
            and isinstance(term.op, ast.Mult)
            and control._driver(term.right) == driver
        )
    ]
    formula["equations"][target] = "+".join(f"({ast.unparse(t)})" for t in rest) or "0"
    del formula["parameters"][key]
    out["graph"]["sources"][target].remove(driver)
    return out


def alternatives(c: dict, spec: dict, anchor: dict, pair: dict, block: dict) -> list:
    """Count existing direct effects once. Independently refit all isolated gains."""
    target, driver = pair["target"], pair["driver"]
    original = deepcopy(spec)
    original["formula"]["parameters"] = anchor.copy()
    direct = _direct(original["formula"], target, block["gains"])
    if len(direct) > 1 or (
        driver in original["graph"]["sources"][target] and not direct
    ):
        raise ValueError("Unisolated or duplicate direct contribution")
    names = set(
        c["external_inputs"] + c.get("auxiliaries", []) + c.get("fixed_covariates", [])
    )
    finding = {"target": target, "driver": driver, "baseline": 0.0, "status": "revise"}
    cases = []
    for kind in POLICY["order"]:
        if kind == "direct" and direct:
            continue  # Already tested by the same-equation control.
        trial = original
        if kind == "filtered" and direct:
            trial = _without_direct(original, direct[0], target, driver)
        free = sorted(set(block["gains"]).intersection(trial["formula"]["parameters"]))
        rate = None
        if kind != "unchanged":
            form = "filtered" if direct else kind
            trial = edits.edit(trial, trial["formula"], finding, form, names)
            added = trial["revision"]["free"]
            free.extend(added)
            if form != "direct":
                rate = added[0]
        cases.append({"name": kind, "spec": trial, "active": free, "rate": rate})
    return cases


def _trace(curves: list, pair: dict) -> dict:
    """Split errors at the largest observed change, with no fixed time landmarks."""
    ids = {r["trajectory_id"]: r for r in curves}
    on, off = ids[pair["on"]], ids[pair["off"]]
    k, i = pair["target"], pair["start"]
    y, p = [
        np.subtract(on[key][k], off[key][k])[i:] for key in ("observed", "predicted")
    ]
    j = int(np.argmax(abs(y)))

    def rms(x):
        return float(np.mean(x * x) ** 0.5) if len(x) else None

    return {
        "time": list(on["time"][i:]),
        "observed": y.tolist(),
        "predicted": p.tolist(),
        "peak_index": j,
        "rise_rmse": rms((p - y)[: j + 1]),
        "recovery_rmse": rms((p - y)[j + 1 :]),
        "relative_rmse": rms(p - y) / rms(y),
        "at_peak": float(p[j]),
    }


def _engines(packet: dict, spec: dict, seed: int) -> list:
    c, train = packet["contract"], packet["train"]
    support = fitting.analyze_support(c, spec, train)
    engines = []
    for steps in POLICY["steps"]:
        engine = fitting._Engine(c, spec, train, support, seed)
        engine.set_resolution(steps)
        engines.append(engine)
    return engines


def _replay(engine, params: dict, pair: dict) -> dict | None:
    fit_replay = engine.replay({"parameters": params})
    if not fit_replay:
        return None
    fit, replay = fit_replay
    return {
        "report": fitting._describe(engine, fit, replay) | {"curves": replay["curves"]},
        "trace": _trace(replay["curves"], pair),
        "hashes": {
            r["trajectory_id"]: content_hash(r["predicted"]) for r in replay["curves"]
        },
    }


def _restricted(engine, reference: dict, arm: dict, index: int, rare: list) -> dict:
    """Use the same protected objective and event limits for every alternative."""
    params = engine.formula["parameters"].copy()
    active, rate = arm["active"], arm["rate"]
    engine.free = np.array([k in active for k in engine.keys])
    start = params.copy()
    if rate:
        dt = max(max(np.diff(r.time)) for r in engine.rows)
        span = np.median([r.time[-1] - r.time[0] for r in engine.rows])
        if span <= dt:
            raise ValueError("Insufficient time resolution for a filter")
        slow, fast = -np.log(span), -np.log(dt)
        params[rate] = float((slow + fast) / 2)
        start[rate] = float(slow + (fast - slow) * (1 + index) / 3)
    elif index:
        start.update(dict.fromkeys(active, 0.0))
        if start == params:
            start[active[0]] = 1.0
    engine.start = engine.vector(params)
    local = reference | {"fit": reference["fit"] | {"parameters": params}}
    search = fit_protection.ProtectedSearch(engine, local, rare, POLICY["calls"])
    if rate:
        i = search.names.index(rate)
        search.lo[i], search.hi[i] = (
            np.array([slow, fast]) - params[rate]
        ) / search.units[i]
    caps = search.caps[: len(engine.rows) * len(engine.names)]
    before = np.array(
        [
            reference["events"][r.trajectory_id][n]
            for n in engine.names
            for r in engine.rows
        ]
    )
    caps -= control.RESERVE * np.maximum(caps - before, 0)
    return search.run(start) | {"initial": start}


def _arm(root, packet, arm, seed, pair, refs, anchors, off, pin):
    from scripts import forecast_domain

    c, train = packet["contract"], packet["train"]
    spec = arm["spec"]
    label = arm["name"]
    meta = {"name": label, "active": arm["active"], "rate": arm["rate"], "spec": spec}
    support = fitting.analyze_support(c, spec, train)
    if (
        integrated_roster.forbidden_uses(c, spec)
        or support["missing"]
        or support["missing_inputs"]
        or set(arm["active"]) & support["fixed"].keys()
        or fitting.common_construction.preflight(c, spec, train)["reasons"]
    ):
        return meta | {"skip": "preflight"}
    engines = _engines(packet, spec, seed)
    shots, tests = [], []
    for i in range(POLICY["starts"]):
        shot = checkpoint(
            root,
            f"{label}-{i}",
            content_hash([pin, arm, i]),
            partial(
                _restricted,
                engines[0],
                refs[0]["report"],
                arm,
                i,
                support["rare_events"],
            ),
        )
        checks = []
        for e, ref, anchor in zip(engines, refs, anchors, strict=True):
            check = _replay(e, shot["parameters"], pair) if shot["parameters"] else None
            if not check:
                checks.append({"violations": ["no verified replay"]})
                continue
            report = check["report"]
            lost = fit_protection.violations(ref["report"], report)
            if any(check["hashes"][k] != anchor["hashes"][k] for k in off):
                lost.append("changed an unexposed prediction")
            checks.append(check | {"violations": lost})
        test = control._compare(shot, checks, i)
        tests.append(test)
        reasons = list(test["violations"])
        for check in checks:
            if "report" not in check:
                continue
            report = check["report"]
            reasons.extend(report["reasons"])
            if report["contrasts"]["failures"] or report["contrasts"]["unresolved"]:
                reasons.append("required contrast")
            reasons.extend(
                joint_construction.check(packet["responses"], spec, train, report)
            )
        fine = checks[-1]
        item = {"shot": shot, "violations": test["violations"]}
        if "report" in fine:
            report = fine["report"]
            gaps = forecast_domain.check(c, spec, report["fit"], train)
            if gaps:
                reasons.append("between-sample domain")
            item.update(
                nmse=report["nmse"],
                trace=fine["trace"],
                domain=gaps,
                off_unchanged=all(
                    fine["hashes"][k] == anchors[-1]["hashes"][k] for k in off
                ),
            )
        shots.append(item | {"reasons": sorted(set(reasons))})
    agree = fitting._agreement(tests, 2)
    passed = agree and all(not s["reasons"] for s in shots)
    measures = [s for s in shots if s.get("trace") and not s["violations"]]
    best = min(measures, key=lambda s: s["trace"]["relative_rmse"], default=None)
    return meta | {
        "starts": shots,
        "agreement": agree,
        "passed": passed,
        "best": shots.index(best) if best else None,
    }


def investigate(root: Path, packet: dict, spec: dict, parent: dict, pin: str) -> dict:
    """Use the observed training contrast even if unrestricted fitting stalled."""
    c, rows = packet["contract"], packet["train"]
    if parent["input_sha256"] != content_hash(
        [{"required_inputs": [], **c}, spec, rows]
    ):
        raise ValueError("Wrong training receipt")
    if not parent["fit"]:
        return {"skip": "no replayable fit"}
    pair = integrated_recovery._selected(parent)["contrasts"]["strongest_rare_mismatch"]
    if not pair:
        return {"skip": "no failed required rare contrast"}
    driver, target = pair["driver"], pair["target"]
    info = {"pair": pair, "parent_agreement": parent["numerical_agreement"]}
    off = [r["trajectory_id"] for r in rows if not any(r["inputs"][driver])]
    if (
        len(off) != len(rows) - 1
        or pair["on"] in off
        or any(r["inputs"][driver][0] for r in rows)
    ):
        return info | {"skip": "need one exposure from zero with a matched control"}
    if c.get("balance") or spec["evidence"].get("transfer"):
        return info | {"skip": "requires a conserved transfer edit"}
    try:
        block = control.coordinates(
            spec["formula"], driver, target, c.get("directions", [])
        )
        if (
            set(block["gains"] + list(block["orientation"]))
            & parent["support"]["fixed"].keys()
        ):
            return info | {"skip": "inactive coefficient"}
        params = parent["fit"]["parameters"]
        corrected = control._anchor(
            params, spec["formula"]["parameters"], block["orientation"]
        )
        arms = alternatives(c, spec, corrected, pair, block)
    except ValueError as exc:
        return info | {"skip": str(exc)}
    engines = _engines(packet, spec, parent["seed"])
    refs = [_replay(e, params, pair) for e in engines]
    anchors = [_replay(e, corrected, pair) for e in engines]
    if not all(refs + anchors):
        return info | {"skip": "reference replay failed"}
    if any(
        fit_protection.violations(r["report"], a["report"])
        for r, a in zip(refs, anchors, strict=True)
    ):
        return info | {"skip": "orientation failed protection"}
    info.update(
        off=off,
        reference=refs[-1]["trace"],
        orientation=anchors[-1]["trace"],
        anchor_changes={k: v for k, v in corrected.items() if params[k] != v},
    )
    results = []
    for arm in arms:
        if not arm["active"]:
            continue
        result = _arm(root, packet, arm, parent["seed"], pair, refs, anchors, off, pin)
        results.append(result)
        if result.get("passed") and arm["name"] == "unchanged":
            break
    return info | {"arms": results}
