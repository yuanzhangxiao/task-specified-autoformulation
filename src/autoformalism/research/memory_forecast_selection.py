"""Training-only promotion of matched scalar and memory forecasts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from math import isfinite
from numbers import Real

from autoformalism.research.finite_revision_search import _score


def _panel(
    panel: Mapping, expected_events: set[str], feature_masks: dict
) -> tuple[set, set, Fraction | None, list[str]]:
    """Read event measurements and invalidate the mean on a forecast failure."""
    events = panel["events"]
    if not isinstance(events, Mapping) or set(events) != expected_events:
        raise ValueError("Every candidate must use the complete registered event panel")
    passed, failed, errors = set(), set(), []
    total = Fraction()
    for event, score in events.items():
        if "error" in score:
            if set(score) != {"error"} or not isinstance(score["error"], str):
                raise ValueError("Malformed forecast failure")
            errors.append(event)
            continue
        features, nmse = _score(score)
        mask = {key: value is not None for key, value in features.items()}
        if feature_masks.setdefault(event, mask) != mask:
            raise ValueError(f"Feature names or applicability differ on {event}")
        total += nmse
        passed.update((event, key) for key, value in features.items() if value is True)
        failed.update((event, key) for key, value in features.items() if value is False)
    return passed, failed, None if errors else total / len(events), sorted(errors)


def select_forecasts(
    rows: Mapping[str, dict],
    base_parent_ids: Sequence[str],
    *,
    nmse_limit: float = 0.10,
) -> dict:
    """Choose a fixed forecast using its fitting and training-selection events.

    A strict candidate passes all measured features and both mean NMSE limits.
    A protected improvement preserves every passing check of its retained start,
    repairs at least one failed check, and meets selection shapes and both limits.
    Only actions from an upstream eligible start can be promoted. Archived
    controls use the identical diagnostics. Strict candidates prefer lower cost,
    then summed mean NMSE and ID. Protected improvements first prefer most
    repaired features. Promotion of a lag additionally requires reproduction of
    all material fitting turns (a supplied boolean). Any supplied negative turn
    check also vetoes scalar promotion. Retained starts remain fallback options.

    Fitting and selection summaries must expose their full disjoint training
    event maps. Observation-based feature applicability is shared by all models.
    A failed parent's incomplete measurements cannot support protected promotion.
    """
    if (
        type(nmse_limit) is bool
        or not isinstance(nmse_limit, Real)
        or (not isfinite(nmse_limit) or nmse_limit < 0)
    ):
        raise ValueError("Expected a finite nonnegative NMSE limit")
    limit = Fraction.from_float(float(nmse_limit))
    if (
        isinstance(base_parent_ids, (str, bytes))
        or not isinstance(base_parent_ids, Sequence)
        or any(not isinstance(start, str) or not start for start in base_parent_ids)
        or len(set(base_parent_ids)) != len(base_parent_ids)
    ):
        raise ValueError("Expected distinct eligible start IDs")
    eligible = set(base_parent_ids)
    retained = {}
    starts = set()
    for key, row in rows.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Expected a named candidate")
        start, kind, cost = row["start"], row["kind"], row["cost"]
        if (
            not isinstance(start, str)
            or not start
            or kind not in ("retain", "scalar", "lag")
            or type(cost) is not int
            or cost < 0
        ):
            raise ValueError("Invalid start, operation or structural cost")
        starts.add(start)
        if kind == "retain":
            if start in retained:
                raise ValueError("Multiple retained comparisons for one start")
            retained[start] = key
    if starts != retained.keys() or not eligible <= starts:
        raise ValueError(
            "Every compared or eligible start must have a retained forecast"
        )

    panels = ("fitting", "selection")
    measurements = {}
    masks = {}
    if rows:
        anchor = rows[min(retained.values())]
        events = {p: set(anchor[p]["events"]) for p in panels}
        if (
            any(not s for s in events.values())
            or events["fitting"] & events["selection"]
            or any(
                not isinstance(e, str) or not e.startswith("train_") or len(e) <= 6
                for s in events.values()
                for e in s
            )
        ):
            raise ValueError("Expected nonempty disjoint training event panels")
        for key, row in rows.items():
            measurements[key] = [_panel(row[p], events[p], masks) for p in panels]

    diagnostics, rank = {}, {}
    strict, improvements, fallback = [], [], []
    for key, row in sorted(rows.items()):
        current = measurements[key]
        parent = measurements[retained[row["start"]]]
        passed = current[0][0] | current[1][0]
        failed = current[0][1] | current[1][1]
        lost = (parent[0][0] | parent[1][0]) & failed
        fixed = (parent[0][1] | parent[1][1]) & passed
        means = [panel[2] for panel in current]
        within_limit = all(m is not None and m <= limit for m in means)
        selection_pass = within_limit and not current[1][1]
        strict_shapes = selection_pass and not failed
        turns = row.get("turns_reproduced")
        if "turns_reproduced" in row and type(turns) is not bool:
            raise ValueError("Expected a boolean measured-turn verdict")
        turn_pass = turns is True or (turns is None and row["kind"] != "lag")
        strict_pass = strict_shapes and turn_pass
        complete_parent = all(panel[2] is not None for panel in parent)
        improved = (
            selection_pass
            and complete_parent
            and bool(fixed)
            and not lost
            and turn_pass
        )
        promotable = row["start"] in eligible
        diagnostics[key] = {
            "control_only": not promotable,
            "kind": row["kind"],
            "start": row["start"],
            "cost": row["cost"],
            "mean_nmse": {
                p: float(m) if m is not None else None
                for p, m in zip(panels, means, strict=True)
            },
            "failed_features": sorted([e, f] for e, f in failed),
            "lost": sorted([e, f] for e, f in lost),
            "repaired": sorted([e, f] for e, f in fixed),
            "failed_forecasts": sorted(current[0][3] + current[1][3]),
            "strict_shapes": strict_shapes,
            "turns_reproduced": turns,
            "strict": strict_pass,
            "protected_improvement": improved,
            "qualified_selection": selection_pass,
        }
        if not promotable or not selection_pass:
            continue
        rank[key] = (row["cost"], sum(means), key)
        if strict_pass:
            strict.append(key)
        if improved:
            improvements.append(key)
        if row["kind"] == "retain":
            fallback.append(key)

    if strict:
        selected = min(strict, key=rank.__getitem__)
        reason = "strict_adequacy"
    elif improvements:
        selected = min(
            improvements, key=lambda k: (-len(diagnostics[k]["repaired"]), rank[k])
        )
        reason = "protected_improvement"
    elif fallback:
        selected = min(fallback, key=rank.__getitem__)
        reason = "retained_parent"
    else:
        selected, reason = None, "no_qualified_parent"
    return {
        "strict": strict,
        "eligible_improvements": improvements,
        "selected": selected,
        "reason": reason,
        "selected_kind": None if selected is None else rows[selected]["kind"],
        "diagnostics": diagnostics,
    }
