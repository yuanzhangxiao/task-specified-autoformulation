"""One training-only decision for a graph from the public constructor."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from threading import Lock

import numpy as np

from autoformalism.research import (
    adaptive_fitting,
    common_construction,
    decay_conflict,
    feasible_starts,
    fit_contrasts,
    fit_information,
    fit_progress,
    fit_protection,
    guarded_fit,
    response_shape,
    structural_error,
)
from autoformalism.research import common_admission as gates
from autoformalism.research import discovery_checks as checks
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.fit_feedback import feedback, landmarks
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.research.staged_fit_search import Search, weights
from autoformalism.staged_topology import content_hash

PROTOCOL = "candidate-fitting-1"
_DIAGNOSTICS: OrderedDict[str, dict] = OrderedDict()
_DIAGNOSTIC_LOCK = Lock()


def _diagnose(contract: dict, spec: dict, train: list[dict]) -> dict:
    """Reuse local proofs for parameter-only restarts after input validation."""
    formula = spec["formula"]
    # All allowed shared gains are covered by one proof. Changes to their
    # starting values, the optimizer or the seed cannot change this bound.
    key = content_hash(
        [
            structural_error.PROTOCOL,
            checks.MEAN_LIMIT,
            checks.POINTWISE,
            contract,
            spec["graph"],
            formula["equations"],
            formula["initializers"],
            sorted(formula["parameters"]),
            train,
        ]
    )
    with _DIAGNOSTIC_LOCK:
        if key not in _DIAGNOSTICS:
            _DIAGNOSTICS[key] = structural_error.assess(contract, spec, train)
            if len(_DIAGNOSTICS) > 16:
                _DIAGNOSTICS.popitem(last=False)
        _DIAGNOSTICS.move_to_end(key)
        # Returned records are mutable and may be edited by the caller.
        return deepcopy(_DIAGNOSTICS[key])


class _Engine(Search):
    """Use the constructor's typed replay for ordinary and storage systems."""

    guarded = False

    def replay(self, point: dict) -> tuple[dict, dict] | None:
        params = point["parameters"]
        if params is None:
            return None
        fit = {
            "status": "fitted",
            "graph_sha256": content_hash(self.graph),
            "formula_sha256": content_hash(self.formula),
            "parameters": params,
            "scales": self.scales,
            "effective_sources": solver._effective_sources(
                self.graph, self.formula, params
            ),
            "rk4_substeps": self.substeps,
        }
        replay = gates.replay(self.spec, fit, self.train, "train", self.contract)
        point["replay_reasons"] = replay["reasons"]
        if replay["reasons"]:
            return None
        point["training_nmse"] = replay["nmse"]
        return fit, replay


def _describe(e: Search, fit: dict, replay: dict) -> dict:
    """Collect the data used for a decision separately from dense curves."""
    curves = replay["curves"]
    points, events = landmarks(curves, e.scales)
    audit = gates.assess(e.contract, e.spec, fit, e.train)
    audit.pop("curves", None)
    inputs = gates.qualify(e.contract, e.spec, fit, e.train, replay)
    contrasts = fit_contrasts.assess(e.contract, e.train, curves, e.scales)
    return {
        "fit": fit,
        "nmse": replay["nmse"],
        "per_target": replay["per_target"],
        "events": {r["trajectory_id"]: checks.error([r], e.scales)[1] for r in curves},
        "grid_gap": replay["features"]["grid_gap"],
        "points": points,
        "landmarks": events,
        "contrasts": contrasts,
        "audit": audit,
        "input_use": inputs,
        "reasons": sorted(set(audit["reasons"] + inputs["reasons"])),
    }


def _verified(e: Search, record: dict) -> bool:
    """Independently replay one pooled checkpoint and retain its diagnostics."""
    verified = e.replay(record)
    earlier = record.get("progress", {}).get("soft_checkpoint")
    if verified is None and earlier and earlier["parameters"] != record["parameters"]:
        verified = e.replay(earlier)
        if verified is not None:
            # Keep every charge. The later solver stop cannot certify an
            # earlier checkpoint, nor justify a restart from that point.
            record["progress"]["discarded_extension"] = {
                k: record[k]
                for k in ("parameters", "objective", "stop", "replay_reasons")
            }
            record.update(earlier, stop="earlier_checkpoint", terminal_matches=False)
    if verified is None:
        return False
    record["report"] = _describe(e, *verified)
    if e.guarded:
        record["interval"] = guarded_fit.check(e, record["parameters"])
        guarded_fit.describe(record, verified[1]["curves"])
    return True


def _pooled(
    e: Search,
    budget: int,
    grids: tuple[int, ...] = (2, 4, 8),
    *,
    reserve: int = 0,
    progress: bool = False,
) -> list[dict]:
    """Use the same initial allowance. An unusable checkpoint can unlock reserve."""
    w = weights(e.rows, e.names, [], [])
    attempts = []
    avoid = None
    for index, start in enumerate(e.starts):
        x, left = start, budget + reserve
        for steps in grids:
            if e.substeps != steps:
                e.set_resolution(steps)
            if progress:
                # A finer grid has a different objective. Discard earlier
                # progress measurements and use only the unspent allowance.
                shot = feasible_starts.search(
                    e,
                    x,
                    w,
                    left,
                    index=index,
                    avoid=avoid,
                    soft_limit=min(left, budget),
                )
                replacement = shot.get("start_recovery", {}).get("replacement")
                if replacement is not None:
                    avoid = replacement
            elif reserve:
                shot = adaptive_fitting.pooled_search(
                    e, x, w, budget, reserve, index, attempts
                )
            else:
                shot = e.search(x, w, left)
            left -= shot["calls"]
            record = shot | {"start": index, "steps": steps, "stage": "pooled"}
            attempts.append(record)
            if _verified(e, record):
                break
            if not left or "resolution_unverified" not in record.get(
                "replay_reasons", []
            ):
                break
            x = e.vector(shot["parameters"])
    return attempts


def _needs_protection(record: dict) -> bool:
    base = record["report"]
    return bool(
        base["points"]
        or base["contrasts"]["strongest_rare_mismatch"]
        or record.get("interval", {}).get("reasons")
    )


def _finish_pooled(e: Search, attempts: list, left: list[int]) -> None:
    """Continue capped starts only when no replay asks for protected fitting.

    Leave exactly one retained report per start. A worse continuation, a new
    guard failure or an unverified point cannot erase the earlier checkpoint.
    """
    valid = [r for r in attempts if "report" in r]
    if len(valid) != len(e.starts) or any(map(_needs_protection, valid)):
        return
    w = weights(e.rows, e.names, [], [])
    for old in valid:
        remaining = left[old["start"]]
        if old["stop"] != "budget" or remaining <= int(e.free.sum()):
            continue
        if e.substeps != old["steps"]:
            e.set_resolution(old["steps"])
        trial = e.search(e.vector(old["parameters"]), w, remaining)
        accept = (
            _verified(e, trial)
            and not _needs_protection(trial)
            and trial["training_nmse"] <= old["training_nmse"]
            and not fit_protection.violations(old["report"], trial["report"])
        )
        prior = {
            k: old[k]
            for k in ("parameters", "training_nmse", "stop", "calls", "failures")
        }
        if accept:
            old.update(trial)
        old["calls"] = prior["calls"] + trial["calls"]
        old["failures"] = prior["failures"] + trial["failures"]
        old["continuation"] = {
            "from": prior,
            "accepted": accept,
            "calls": trial["calls"],
            "stop": trial["stop"],
            "training_nmse": trial.get("training_nmse"),
        }


def _score(e: Search, curves: list, search: fit_protection.ProtectedSearch) -> float:
    by_id = {r["trajectory_id"]: r["predicted"] for r in curves}
    y = np.concatenate(
        [np.array([by_id[r.trajectory_id][n] for n in e.names]) for r in e.rows], axis=1
    )
    errors = (y - e.obs) / e.scale[:, None]
    return float(np.mean(search.residual(errors[..., None]) ** 2))


def _refit(
    e: Search,
    pooled: list,
    anchor: dict,
    rare: list,
    budget: int,
    *,
    interior: bool = False,
    allowances: list[int] | None = None,
) -> list:
    """Freeze one feature operator and reference before either constrained solve."""
    # Limits were measured on the reference's finer grid. Starting below
    # that resolution can make even the reference violate its own caps.
    steps = 2 * max(a["steps"] for a in pooled)
    if e.substeps != steps:
        e.set_resolution(steps)
    # Optimize against the original reference and compare like with like.
    # Grid drift alone must not count as a change caused by refitting.
    check = {"parameters": anchor["fit"]["parameters"]}
    verified = e.replay(check)
    if verified is None:
        return [
            check
            | {
                "start": a["start"],
                "stage": "protected",
                "steps": steps,
                "calls": 0,
                "terminal_matches": False,
                "stop": "reference_replay_failed",
            }
            for a in pooled
        ]
    reference = _describe(e, *verified)
    comparison = {
        "steps": steps,
        "limits": fit_protection.limits(reference),
        "point_error": _point_error(verified[1]["curves"], anchor["points"], e.scales),
    }
    search = fit_protection.ProtectedSearch(e, anchor, rare, budget)
    if e.guarded:
        search.shape = response_shape.operator(e, anchor)
    if interior:
        # A replay gap d (in SD units) can shift an RMS error by up to d.
        # Reserve that much inside the optimizer's limits, keeping the
        # reference feasible. The independent replay caps above never change.
        baseline = np.array(
            [
                *[
                    anchor["events"][r.trajectory_id][n]
                    for n in e.names
                    for r in e.rows
                ],
                *[anchor["per_target"][n] for n in e.names],
                anchor["nmse"],
            ]
        )
        gap = reference["grid_gap"]
        interior_caps = np.maximum(0, np.sqrt(search.caps) - gap) ** 2
        search.caps = np.minimum(
            search.caps,
            np.maximum(baseline + fit_protection.ROUND_OFF / 4, interior_caps),
        )
        comparison["reserve_sd"] = gap
    attempts = []
    for old in pooled:
        if allowances is not None:
            search.limit = allowances[old["start"]]
        if e.guarded:
            shot = guarded_fit.solve(
                search, anchor, rare, old["parameters"], initial=old.get("interval")
            )
        else:
            shot = search.run(old["parameters"])
        record = shot | {"start": old["start"], "steps": steps, "stage": "protected"}
        attempts.append(record)
        replay = e.replay(record)
        if replay is not None:
            record["score"] = _score(e, replay[1]["curves"], search)
            record["report"] = _describe(e, *replay)
            if e.guarded:
                guarded_fit.describe(record, replay[1]["curves"])
            record["comparison"] = comparison
            record["violations"] = fit_protection.violations(
                reference, record["report"]
            )
            # Also preserve all originally adequate directions and public gates.
            record["violations"] = sorted(
                set(record["violations"]).union(
                    fit_protection.lost_responses(anchor, record["report"]),
                    record["interval"]["reasons"] if e.guarded else (),
                )
            )
    return attempts


def _agreement(attempts: list, count: int) -> bool:
    """A budget stop or an earlier feasible checkpoint cannot qualify a branch."""
    eligible = [a for a in attempts if "report" in a and not a.get("violations")]
    if {a["start"] for a in eligible} != set(range(count)) or not all(
        a["terminal_matches"] for a in eligible
    ):
        return False
    for field in ("training_nmse", "objective", "score"):
        losses = [a[field] for a in eligible if field in a]
        if losses and max(losses) > 1.05 * min(losses) + 1e-8:
            return False
    return True


def _rank(a: dict) -> tuple:
    r = a["report"]
    # Retain a domain repair even when a separate response issue remains.
    severity = 2 if a.get("interval", {}).get("reasons") else int(bool(r["reasons"]))
    return (severity, len(r["contrasts"]["failures"]), r["nmse"], a["start"])


def _matches(p: dict) -> tuple:
    return p["trajectory_id"], p["target"], p["index"], p["kind"], p["error"] > 0


def _persistent(reports: list[dict]) -> list:
    """Count distinct events after intersecting evidence from both objectives."""
    first, *rest = reports

    def witnessed(report):
        # All three levels shape a reversal loss. An accurate level by itself
        # cannot count as a signed miss.
        return {_matches(p) for p in report["points"] if abs(p["error"]) > p["floor"]}

    common = witnessed(first)
    for r in rest:
        common.intersection_update(witnessed(r))
    return [
        p
        for p in first["points"]
        if _matches(p) in common
        and len(
            {
                k[0]
                for k in common
                if (k[1], k[3], k[4]) == (p["target"], p["kind"], p["error"] > 0)
            }
        )
        >= 2
    ]


def _choose(anchor: dict, trials: list) -> dict:
    candidates = [r for r in trials if "report" in r and not r["violations"]]
    if not candidates:
        return anchor
    trial = min(candidates, key=lambda a: (_rank(a)[:2], a["score"], _rank(a)[2:]))
    old, new = anchor["report"], trial["report"]
    if _rank(trial)[:2] < _rank(anchor)[:2]:
        return trial
    if (
        old["points"]
        and _rank(trial)[:2] == _rank(anchor)[:2]
        and new["point_error"] < 0.9 * trial["comparison"]["point_error"]
    ):
        return trial
    return anchor


def _point_error(curves: list, points: list, scales: dict) -> float | None:
    if not points:
        return None
    by_id = {r["trajectory_id"]: r["predicted"] for r in curves}
    return float(
        np.mean(
            [
                (
                    (by_id[p["trajectory_id"]][p["target"]][p["index"]] - p["observed"])
                    / scales[p["target"]]
                )
                ** 2
                for p in points
            ]
        )
    )


def _outcome(result: dict, action: str, reasons: list, **kwargs) -> dict:
    result["decision"] = {"action": action, "reasons": reasons, **kwargs}
    if "feedback" not in result:
        result["feedback"] = {
            "next_step": {
                "repair_path": "Restore the required input or mechanism path.",
                "repair_structure": "Resolve the failed structural or history check.",
                "continue_fit": "Recover a checkpoint with a valid independent replay.",
            }[action],
            "equation_review_requested": False,
            "generalization_assessed": False,
        }
    result["feedback"]["action"] = action
    result["feedback"]["reasons"] = reasons
    result["feedback"]["persistent"] = kwargs.get("persistent", [])
    result["feedback"]["supported_by_terminals"] = result["numerical_agreement"]
    if "structural_error" in result:
        result["feedback"]["structural_error"] = structural_error.feedback(
            result["structural_error"]
        )
    result["search_calls"] = sum(a["calls"] for a in result["attempts"])
    if "calls_per_start" in result and adaptive_fitting.enabled():
        result["adaptive"] = adaptive_fitting.ledger(result)
    return result


def fit_candidate(
    contract: dict,
    spec: dict,
    train: list[dict],
    *,
    seed: int = 100,
    calls_per_start: int = 1500,
    diagnose_structure: bool = True,
    guarded: bool = False,
    progress_reserve: int | None = None,
) -> dict:
    """Fit from scratch. An optional retry reserve is inside the per-start cap."""
    if progress_reserve is not None and (
        type(progress_reserve) is not int or progress_reserve < 6
    ):
        raise ValueError("A progress retry requires at least six calls per start")
    return _fit_candidate(
        contract,
        spec,
        train,
        seed=seed,
        calls_per_start=calls_per_start,
        diagnose_structure=diagnose_structure,
        guarded=guarded,
        progress_reserve=progress_reserve,
    )


def _fit_candidate(
    contract: dict,
    spec: dict,
    train: list[dict],
    *,
    seed: int,
    calls_per_start: int,
    diagnose_structure: bool,
    grids: tuple[int, ...] = (2, 4, 8),
    warm: list[dict] | None = None,
    guarded: bool = False,
    progress_reserve: int | None = None,
) -> dict:
    """Use the same admission and decision gates for fresh and continued fits."""
    if (
        type(calls_per_start) is not int
        or calls_per_start < 6
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("Expected a nonnegative seed and at least six calls per start")
    if len(train) < 2:
        raise ValueError("Require at least two training events")
    if type(diagnose_structure) is not bool:
        raise ValueError("Expected a boolean structure diagnostic switch")
    progress = progress_reserve is not None
    if progress and (
        type(progress_reserve) is not int
        or not 0 <= progress_reserve <= calls_per_start - 6
        or adaptive_fitting.enabled()
    ):
        raise ValueError("Invalid or conflicting progress allocation")
    contract = {"required_inputs": [], **contract}
    support = analyze_support(contract, spec, train)
    if any(
        contract["target_domains"][n] not in ("positive", "nonnegative")
        for n in contract["targets"]
    ):
        raise ValueError("Expected positive or nonnegative public target domains")
    result = {
        "nmse": None,
        "per_target": {},
        "selected": None,
        "numerical_agreement": False,
        "protocol": PROTOCOL,
        "seed": seed,
        "calls_per_start": calls_per_start,
        "input_sha256": content_hash([contract, spec, train]),
        "support": support,
        "attempts": [],
        "fit": None,
        "curves": [],
        "information": None,
    }
    if guarded:
        result["guarded"] = True
    if guarded or diagnose_structure:
        result["structural_error"] = _diagnose(contract, spec, train)
        result["decay_blocks"] = decay_conflict.inventory(contract, spec)
    if support["missing_inputs"] or support["missing"]:
        reasons = [
            f"{name} has no route to a target" for name in support["missing_inputs"]
        ]
        reasons.extend(
            f"{p['source']} to {p['target']}: {p['status']}" for p in support["missing"]
        )
        return _outcome(result, "repair_path", reasons)
    # Only the pooled bound excludes every possible shared parameter vector
    # under the training objective. A pointwise witness is still advisory.
    if guarded and result["structural_error"]["mean_excluded"]:
        return _outcome(
            result, "repair_structure", ["training NMSE lower bound exceeds limit"]
        )
    pre = result["preflight"] = common_construction.preflight(contract, spec, train)
    if pre["reasons"]:
        return _outcome(result, "repair_structure", pre["reasons"])
    engine = _Engine(contract, spec, train, support, seed)
    engine.guarded = guarded
    if not engine.free.any():
        engine.starts = engine.starts[:1]
    if warm is not None:
        if len(warm) != len(engine.starts) or any(
            set(p) != set(engine.keys)
            or any(p[k] != v for k, v in support["fixed"].items())
            or not np.isfinite(engine.vector(p)).all()
            for p in warm
        ):
            raise ValueError("Invalid continuation starts")
        engine.starts = tuple(engine.vector(p) for p in warm)
    result["starts"] = [
        dict(zip(engine.keys, x.tolist(), strict=True)) for x in engine.starts
    ]
    primary = calls_per_start - (progress_reserve or 0)
    reserve = primary // 3
    adaptive = adaptive_fitting.enabled()
    if progress:
        result["progress_budget"] = {
            "policy": fit_progress.POLICY,
            "primary": primary,
            "reserve": progress_reserve,
        }
        attempts = _pooled(
            engine, primary - reserve, grids, reserve=reserve, progress=True
        )
    else:
        attempts = _pooled(
            engine, primary - reserve, grids, reserve=reserve if adaptive else 0
        )
    result["attempts"] = attempts
    allowances = None
    if adaptive:
        allowances = adaptive_fitting.remaining(
            attempts, calls_per_start, len(engine.starts)
        )
        _finish_pooled(engine, attempts, allowances)
        allowances = adaptive_fitting.remaining(
            attempts, calls_per_start, len(engine.starts)
        )
    pooled = [a for a in attempts if "report" in a]
    if not pooled:
        return _outcome(result, "continue_fit", ["no checkpoint passed replay"])
    anchor = min(pooled, key=_rank)
    base = anchor["report"]
    settled = _agreement(attempts, len(engine.starts))
    needed = bool(base["points"] or base["contrasts"]["strongest_rare_mismatch"])
    if guarded and any(a["interval"]["reasons"] for a in pooled):
        needed = True
    result["protected_needed"] = needed
    trials = []
    if progress:
        # Protection can draw on the retry only once both overall fits
        # have terminal agreement. Otherwise preserve the finer retry.
        allowances = adaptive_fitting.remaining(
            attempts, calls_per_start if settled else primary, len(engine.starts)
        )
        if not settled:
            allowances = [min(n, reserve) for n in allowances]
        result["progress_budget"].update(
            pooled_agreement=settled, protected_allowances=allowances
        )
    if needed and engine.free.any() and len(pooled) == len(engine.starts):
        if allowances is not None and min(allowances) == 0:
            # A missing protected solve is never evidence of agreement.
            settled = False
        else:
            result["limits"] = fit_protection.limits(base)
            trials = _refit(
                engine,
                pooled,
                base,
                support["rare_events"],
                reserve,
                interior=warm is not None,
                allowances=allowances,
            )
            attempts.extend(trials)
            settled = settled and _agreement(trials, len(engine.starts))
    for a in [anchor, *trials]:
        if "report" in a:
            if engine.substeps != a["steps"]:
                engine.set_resolution(a["steps"])
            _, replay = engine.replay(a)
            a["report"]["point_error"] = _point_error(
                replay["curves"], base["points"], engine.scales
            )
    picked = _choose(anchor, trials)
    if guarded and picked["interval"]["reasons"]:
        settled = False
    return _finish(result, engine, picked, settled)


def _finish(result: dict, e: Search, picked: dict, settled: bool) -> dict:
    if e.substeps != picked["steps"]:
        e.set_resolution(picked["steps"])
    fit, replay = e.replay(picked)
    info = fit_information.assess(e, fit["parameters"])
    report = picked["report"]
    result.update(
        fit=fit,
        curves=replay["curves"],
        information=info,
        selected={"start": picked["start"], "stage": picked["stage"]},
        numerical_agreement=settled,
        nmse=report["nmse"],
        per_target=report["per_target"],
    )
    repeated = (
        _persistent(
            [report, *[a["report"] for a in result["attempts"] if "report" in a]]
        )
        if settled
        else []
    )
    contrasts = report["contrasts"]
    if contrasts["unresolved"]:
        action, reasons = "insufficient_excitation", contrasts["unresolved"]
    elif not settled:
        action, reasons = "continue_fit", ["independent terminal agreement unconfirmed"]
    elif info["status"] == "unresolved":
        action, reasons = "check_numerics", info["reasons"]
    elif contrasts["failures"]:
        action, reasons = "review_input", contrasts["failures"]
    elif set(report["reasons"]) - {"training mean error above limit"}:
        action, reasons = "review_constraints", report["reasons"]
    elif repeated:
        action, reasons = "review_equations", ["repeated same-sign feature error"]
    elif report["reasons"]:
        action, reasons = "review_fit", report["reasons"]
    else:
        action, reasons = "retain", []
    result["feedback"] = feedback(e, report, action, repeated)
    if e.guarded:
        result["feedback"]["interval"] = picked["interval"]
        result["feedback"]["response_shape"] = report["response_shape"]
    if "decay_blocks" in result and contrasts["strongest_rare_mismatch"]:
        # This conditional proof needs the event budget from the selected
        # replay. It can justify a local edit without claiming convergence.
        proof = decay_conflict.assess(e.contract, e.spec, e.train, report)
        result["feedback"]["shared_decay"] = proof
        if proof["action"] == "review_control":
            result["feedback"].update(
                equation_review_requested=True,
                next_step=(
                    "Check the unforced control against continuous-time replay "
                    "before revising the intervention pathway."
                ),
            )
        if proof["action"] == "review_shared_rates":
            result["feedback"].update(
                equation_review_requested=True,
                next_step=(
                    "Test separate input timing under the control event limit. "
                    "Keep the numerical decision for other discrepancies."
                ),
            )
    return _outcome(result, action, reasons, persistent=repeated)
