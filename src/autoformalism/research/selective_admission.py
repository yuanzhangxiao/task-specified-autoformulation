"""Compare replayed training losses without modifying the locked model."""

import math
from collections.abc import Sequence
from typing import TypedDict


class Replay(TypedDict):
    """One independently replayed terminal. Initial contains free coordinates only."""

    start: int
    initial: dict[str, float]
    losses: dict[str, float]
    budget: int
    calls: int
    replayed: bool
    terminal_matches: bool
    mechanism_ok: bool
    guards_ok: bool
    confirmed: bool


def _finite(x: object) -> bool:
    try:
        return (
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
        )
    except OverflowError:
        return False


def _valid(values: dict, *, signed: bool = False) -> bool:
    return isinstance(values, dict) and all(
        isinstance(k, str) and k.strip() and _finite(v) and (signed or v >= 0)
        for k, v in values.items()
    )


def _issues(
    rows: Sequence[Replay], incumbent: dict[str, float], objective: str
) -> list[str]:
    """Check both independent starts and the existing terminal agreement rule."""
    if (
        not isinstance(rows, Sequence)
        or len(rows) != 2
        or any(not isinstance(r, dict) or type(r.get("start")) is not int for r in rows)
        or {r["start"] for r in rows} != {0, 1}
    ):
        return ["missing_or_duplicate_start"]
    issues = []
    for r in rows:
        for flag in (
            "replayed",
            "terminal_matches",
            "mechanism_ok",
            "guards_ok",
            "confirmed",
        ):
            if r.get(flag) is not True:
                issues.append(f"start_{r['start']}/{flag}")
        if (
            type(r.get("budget")) is not int
            or type(r.get("calls")) is not int
            or not 0 < r["calls"] <= r["budget"]
        ):
            issues.append("invalid_budget_or_calls")
        if not _valid(r.get("losses")) or r["losses"].keys() != incumbent.keys():
            issues.append("invalid_or_unmatched_losses")
        if not _valid(r.get("initial"), signed=True):
            issues.append("invalid_start")
    if issues:
        return issues
    left, right = (r["initial"] for r in rows)
    if left.keys() != right.keys() or left == right:
        issues.append("inconsistent_or_identical_starts")
    losses = [r["losses"][objective] for r in rows]
    if max(losses) > 1.05 * min(losses) + 1e-8:
        issues.append("start_disagreement")
    return issues


def decide(
    incumbent: dict[str, float],
    control: Sequence[Replay],
    challenger: Sequence[Replay],
    *,
    objective: str,
    allowances: dict[str, float],
    minimum_gain: float,
) -> dict:
    """Require a strict objective gain and protect every other measured loss.

    The caller supplies a frozen measurement manifest through incumbent keys.
    All allowances and gains are absolute, in normalized squared-error units.
    The worse challenger must clear each comparator's best replay for each row.
    Positive margins indicate remaining headroom after applying the thresholds.
    """
    result = {
        "status": "keep_incumbent",
        "change_locked_decision": False,
        "reasons": [],
        "violations": [],
        "margins": {},
        "margins_over_incumbent": {},
        "margins_over_control": {},
        "gain_over_incumbent": None,
        "gain_over_control": None,
    }
    if (
        not _valid(incumbent)
        or not isinstance(objective, str)
        or objective not in incumbent
        or not _valid(allowances)
        or allowances.keys() | {objective} != incumbent.keys()
        or not _finite(minimum_gain)
        or minimum_gain < 0
    ):
        return result | {"reasons": ["invalid_measurement_contract"]}
    reasons = [
        f"{name}/{issue}"
        for name, rows in (("control", control), ("challenger", challenger))
        for issue in _issues(rows, incumbent, objective)
    ]
    if reasons:
        return result | {"reasons": sorted(set(reasons))}
    if len({r["budget"] for r in (*control, *challenger)}) != 1:
        return result | {"reasons": ["unmatched_budgets"]}
    initial = {r["start"]: r["initial"] for r in control}
    for r in challenger:
        base, trial = initial[r["start"]], r["initial"]
        if len(trial) != len(base) + 1 or not base.items() <= trial.items():
            return result | {"reasons": ["unmatched_initial_coordinates"]}

    for key in sorted(incumbent):
        worst = max(r["losses"][key] for r in challenger)
        best = min(r["losses"][key] for r in control)
        for name, reference in (("incumbent", incumbent[key]), ("control", best)):
            gain = float(reference) - float(worst)
            if key == objective:
                result[f"gain_over_{name}"] = gain
                margin = gain - float(minimum_gain)
            else:
                margin = gain + float(allowances[key])
            if not math.isfinite(margin):
                return result | {"reasons": ["nonfinite_margin"]}
            result[f"margins_over_{name}"][key] = margin
        result["margins"][key] = min(
            result["margins_over_incumbent"][key], result["margins_over_control"][key]
        )
    margins = result["margins"]
    result["violations"] = [k for k, v in margins.items() if k != objective and v < 0]
    if margins[objective] <= 0:
        result["reasons"].append("insufficient_objective_gain")
    if result["violations"]:
        result["reasons"].append("protected_loss_increase")
    if not result["reasons"]:
        result["status"] = "challenger_supported"
    return result
