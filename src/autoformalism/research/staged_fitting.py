"""Opt-in numerical interface for candidate graphs from automatic construction."""

from __future__ import annotations

from collections import Counter

import numpy as np

from autoformalism.research import discovery_checks as checks
from autoformalism.research.fitting_features import nominate_features
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.research.staged_fit_search import Search, weights
from autoformalism.staged_topology import content_hash


def _measure(replay, scales, points, rare):
    """Compare the same baseline-selected time points under every objective."""
    curves = {r["trajectory_id"]: r for r in replay["curves"]}
    errors = []
    for p in points:
        k = p["target"]
        y = curves[p["trajectory_id"]]["predicted"][k][p["index"]]
        errors.append((y - p["observed"]) / scales[k])
    events = {k: checks.error([c], scales)[0] for k, c in curves.items()}
    return {
        "by_event": events,
        "rare_by_target": {k: checks.error([curves[k]], scales)[1] for k in rare},
        "point_mse": float(np.mean(np.square(errors))) if errors else None,
        "rare_nmse": float(np.mean([events[k] for k in rare])) if rare else None,
    }


def _key(p):
    return p["trajectory_id"], p["target"], p["index"], p["error"] > 0


def _continue(engine, warm, points, rare, weight, limit):
    """Continue both starts separately, retaining eligible earlier checkpoints."""
    candidates, attempts = [], []
    matches = set(map(_key, points))
    for i, (parent, previous) in enumerate(warm):
        x = parent["parameters"]
        initial = engine.starts[i] if x is None else engine.vector(x)
        shot = engine.search(initial, weight, limit)
        checked = engine.replay(shot)
        attempts.append(shot)
        if checked:
            new = nominate_features(checked[1]["curves"], engine.scales)
            matches.intersection_update(map(_key, new))
        else:
            matches.clear()
        for stage, pair in (("warm", previous), ("refit", checked)):
            if pair is None:
                continue
            fit, replay = pair
            predicted = np.concatenate(
                [
                    np.array([r["predicted"][k] for k in engine.names])
                    for r in replay["curves"]
                ],
                axis=1,
            )
            residual = (predicted - engine.obs) / engine.scale[:, None]
            value = float(np.mean((residual * weight) ** 2))
            candidates.append((value, i, stage, fit, replay))
    calls = sum(x["calls"] for x, _ in warm) + sum(x["calls"] for x in attempts)
    result = {"calls": calls, "attempts": attempts, "eligible": False}
    if not candidates:
        return result | {"reasons": ["no qualified rollout"], "fit": None}
    # Recheck public mechanisms, signs and domain guards before promotion.
    best = None
    seen = set()
    for value, i, stage, fit, replay in sorted(candidates, key=lambda c: c[:3]):
        identity = content_hash(fit["parameters"])
        if identity in seen:
            continue
        seen.add(identity)
        audit = checks.training_checks(engine.contract, engine.spec, fit, engine.train)
        needed = set(engine.contract.get("required_inputs", []))
        used = audit["features"]["external_inputs_by_target"]
        missing = sorted(needed.difference(*used.values()))
        reasons = audit["reasons"] + [f"unused forcing {k}" for k in missing]
        if best is None or not reasons:
            best = {
                "fit": fit,
                "audit": audit,
                "reasons": reasons,
                "eligible": not reasons,
                "stage": stage,
                "start": i,
                "fine_objective": value,
                "remaining": nominate_features(replay["curves"], engine.scales),
                **_measure(replay, engine.scales, points, rare),
            }
        if not reasons or needed.intersection(engine.unreachable):
            break
    return (
        result
        | best
        | {
            "repeated": [p for p in points if _key(p) in matches],
        }
    )


def _settled(arm):
    """A conservative local diagnostic, never an optimum certificate."""
    attempts = arm["attempts"]
    if any(
        "training_nmse" not in x
        or not x["terminal_matches"]
        or x["stop"] in ("budget", "solver_limit", "numerical_failure")
        for x in attempts
    ):
        return False
    x, y = (a["training_nmse"] for a in attempts)
    return max(x, y) <= 1.05 * min(x, y) + 1e-8


def _decision(support: dict, arms: dict) -> dict:
    """A numerical recommendation based entirely on fitting-side evidence."""
    base, trial = arms["pooled"], arms["adaptive"]
    if support["missing_inputs"] or support["missing"]:
        return {"action": "repair_path", "selected": None}
    if any(
        row["status"] in ("constant", "unexcited") and row["reachable_targets"]
        for row in support["inputs"].values()
    ):
        return {"action": "insufficient_excitation", "selected": None}
    if not base["eligible"] and not trial["eligible"]:
        return {"action": "check_fit_and_constraints", "selected": None}
    selected = "pooled" if base["eligible"] else "adaptive"
    if base["eligible"] and trial["eligible"]:
        a, b = base["audit"], trial["audit"]
        keep = b["nmse"] <= a["nmse"] * 1.05 + 1e-8 and all(
            b["per_target"][n] <= v * 1.1 + 1e-8 for n, v in a["per_target"].items()
        )
        goals = [k for k in ("point_mse", "rare_nmse") if base[k] is not None]
        if (
            keep
            and any(trial[k] < 0.9 * base[k] for k in goals)
            and all(trial[k] <= 1.1 * base[k] + 1e-8 for k in goals)
        ):
            selected = "adaptive"
    stable = all(_settled(a) and a["eligible"] for a in (base, trial))
    common = set(map(_key, base.get("repeated", []))) & set(
        map(_key, trial.get("repeated", []))
    )
    for arm in (base, trial):
        common.intersection_update(map(_key, arm.get("remaining", [])))
    failures = [p for p in arms[selected].get("remaining", []) if _key(p) in common]
    counts = Counter((p["target"], p["kind"], p["error"] > 0) for p in failures)
    persistent = [
        p for p in failures if counts[p["target"], p["kind"], p["error"] > 0] >= 2
    ]
    action = "retain"
    if not stable:
        action = "check_numerical_reliability"
    elif persistent:
        action = "review_equations"
    return {"action": action, "selected": selected, "persistent": persistent}


def fit_candidate(
    contract: dict,
    spec: dict,
    train: list[dict],
    *,
    seed: int = 100,
    calls_per_start: int = 500,
    audit_missing: bool = False,
) -> dict:
    """Fit one public candidate. Holdout data and historical fits have no slot.

    A common pooled prefix is charged to each alternative. A rare-only diagnostic
    isolates event weighting. Only pooled and adaptive policies can be recommended.
    """
    if type(calls_per_start) is not int or calls_per_start < 2:
        raise ValueError("Expected at least two calls per start")
    support = analyze_support(contract, spec, train)
    pre = checks.preflight(contract, spec, train)
    result = {
        "support": support,
        "preflight": pre,
        "fit_ids": [r["trajectory_id"] for r in train],
        "identity": content_hash(
            [contract, spec, train, seed, calls_per_start, audit_missing]
        ),
        "arms": {},
    }
    if (
        pre["reasons"]
        or support["missing"]
        or (support["missing_inputs"] and not audit_missing)
    ):
        action = (
            "repair_path"
            if support["missing_inputs"] or support["missing"]
            else "preflight_failed"
        )
        return result | {"decision": {"action": action, "selected": None}}
    engine = Search(contract, spec, train, support, seed)
    prefix = calls_per_start * 3 // 5
    pooled = weights(engine.rows, engine.names, [], [])
    warm = []
    for start in engine.starts:
        shot = engine.search(start, pooled, prefix)
        warm.append((shot, engine.replay(shot)))
    result["warm"] = [x for x, _ in warm]
    eligible = [r for _, r in warm if r]
    points, information = [], {"status": "no_qualified_prefix", "calls": 0}
    if eligible:
        fit, replay = min(eligible, key=lambda pair: pair[1]["nmse"])
        points = nominate_features(replay["curves"], engine.scales)
        information = engine.information(fit["parameters"])
    result.update(nominations=points, information=information)
    rare = support["rare_events"]
    arms = result["arms"]
    for policy in ["pooled", "adaptive"] + (["rare"] if rare else []):
        weight = weights(
            engine.rows,
            engine.names,
            rare if policy != "pooled" else [],
            points if policy == "adaptive" else [],
        )
        if policy != "pooled" and np.array_equal(weight, pooled):
            arms[policy] = arms["pooled"]
        elif policy == "rare" and not points:
            arms[policy] = arms["adaptive"]
        else:
            arms[policy] = _continue(
                engine, warm, points, rare, weight, calls_per_start - prefix
            )
    return result | {"decision": _decision(support, arms)}
