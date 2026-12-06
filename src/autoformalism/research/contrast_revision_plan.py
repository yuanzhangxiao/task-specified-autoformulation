"""Nominate revisions by localizing errors in signed contrasts of fitting events."""

from itertools import combinations_with_replacement

import numpy as np

from autoformalism.research.contrast_nmse_screen import FIT_MARGIN_SLACK, _number
from autoformalism.research.isolated_contrast_bound import single_active_bounds
from autoformalism.research.witness_quadratic_fit import Problem


def _forcing(problem: Problem, term: dict) -> dict:
    """Evaluate each degree-at-most-two forcing on interval ends and midpoints."""
    cols = [problem.model["names"].index(k) for k in term["inputs"]]
    result = {}
    for event, e in sorted(problem.events.items()):
        centered = e.signals[:, cols] - term["centers"]
        values = np.empty(2 * len(centered) - 1)
        values[::2] = np.prod(centered, axis=1)
        values[1::2] = np.prod((centered[:-1] + centered[1:]) / 2, axis=1)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite values for a proposed forcing")
        result[event] = values
    return result


def _active(forcing: dict, index: int | None = None) -> list[str]:
    # All response memories start at zero. The forcing at the initial instant
    # has not yet changed the output; later samples include the entire prefix.
    end = None if index is None else (2 * index + 1 if index > 0 else 0)
    return [k for k, v in forcing.items() if np.any(v[:end])]


def _rank(columns: list[dict]) -> dict:
    """Report numerical rank of the training forcings after unit scaling."""
    matrix = np.column_stack(
        [np.concatenate([col[k] for k in sorted(col)]) for col in columns]
    )
    scale = np.max(abs(matrix), axis=0)
    matrix = matrix / np.where(scale > 0, scale, 1)
    singular = np.linalg.svd(matrix, compute_uv=False)
    tolerance = float(singular[0] * max(matrix.shape) * np.finfo(float).eps)
    return {
        "rank": int(sum(singular > tolerance)),
        "column_count": len(columns),
        "singular_values": singular.tolist(),
        "tolerance": tolerance,
    }


def _diagnose(bounds, columns, observed, baseline, problem):
    """Pin a singly reachable event to observation and compute the remaining deficit."""
    witnesses, needs = [], []
    for bound in bounds:
        i, weights = bound["index"], bound["weights"]
        (row,) = single_active_bounds([bound], _active(columns, i), observed, baseline)
        grids = [problem.events[k].time[: i + 1] for k in weights]
        if not all(np.array_equal(grids[0], t) for t in grids):
            raise ValueError("Signed contrast requires aligned fitting times")
        row["time"] = float(grids[0][-1])
        witnesses.append(row)
        if row.get("error_lower_bound", 0) <= 0:
            continue
        event = row["event"]
        w = {k: bound["sign"] * _number(v) for k, v in weights.items()}
        pinned = {k: _number((observed if k == event else baseline)[k][i]) for k in w}
        margin = _number(bound["minimum_change"])
        need = (
            margin * (1 - _number(FIT_MARGIN_SLACK))
            - _number(1e-8)
            - sum(w[k] * pinned[k] for k in w)
        )
        cap, alternatives = {}, {}
        for k, wk in sorted(w.items()):
            if k == event or wk == 0:
                continue
            gap = _number(observed[k][i]) - pinned[k]
            cap[k] = max(0, wk * gap)
            alternatives[k] = {
                "required_delta_if_alone": float(need / wk),
                "direction": "at_least" if wk > 0 else "at_most",
                "observed_minus_baseline": float(gap),
                "max_help_toward_observation": float(cap[k]),
                "sufficient_alone_toward_observation": cap[k] >= need,
            }
        row.update(signed_deficit=float(need), other_events=alternatives)
        needs.append((i, need, cap))
    return witnesses, needs


def plan_revisions(
    problem: Problem, focus: str, initial_term: dict, bounds, parent_curves: dict
) -> dict:
    """Generate a bounded plan to expand the affected training interventions.

    Each nominated forcing must vanish whenever all non-focus inputs stay at
    their reference levels. The diagnostic allows each newly reachable event
    to move freely between its baseline and its observed value at each signed
    contrast sample. Real shared-gain ODEs need a separate constrained fit.
    """
    names = sorted(problem.initial_centers)
    if (
        focus not in names
        or not problem.events
        or any(not k.startswith("train_") for k in problem.events)
    ):
        raise ValueError("Expected fitting events and declared protected input")
    specs = [(n,) for n in names] + list(combinations_with_replacement(names, 2))

    def spec(keys):
        return {
            "inputs": list(keys),
            "centers": [problem.initial_centers[k] for k in keys],
        }

    initial = tuple(initial_term["inputs"])
    if initial not in specs or initial_term != spec(initial) or set(initial) == {focus}:
        raise ValueError("Starting term must preserve isolated protected interventions")
    origin = _forcing(problem, initial_term)
    observed = {k: e.target for k, e in problem.events.items()}
    if observed.keys() != parent_curves.keys():
        raise ValueError("Frozen fitting forecast keys differ")
    witnesses, needs = _diagnose(bounds, origin, observed, parent_curves, problem)
    history = [
        {"action": "start", "term": initial_term, "active_events": _active(origin)},
        {"action": "diagnose", "conflicting_samples": len(needs)},
    ]
    catalogue, eligible, columns = [], [], {}
    for keys in specs:
        if keys == initial:
            continue
        term = spec(keys)
        forcing = columns[keys] = _forcing(problem, term)
        rank = _rank([origin, forcing])
        capacities = []
        for i, deficit, cap in needs:
            active = _active(forcing, i)
            capacity = sum(cap[k] for k in active if k in cap)
            capacities.append(
                {
                    "index": i,
                    "reachable_other_events": [k for k in active if k in cap],
                    "available": float(capacity),
                    "sufficient": capacity >= deficit,
                }
            )
        if set(keys) == {focus}:
            reason = "changes_protected_input_response"
        elif not needs:
            reason = "no_single_event_conflict"
        elif not all(c["sufficient"] for c in capacities):
            reason = "insufficient_support_for_observed_correction"
        elif rank["rank"] < rank["column_count"]:
            reason = "dependent_fitting_forcing"
        else:
            reason = "nominate"
            eligible.append(keys)
        catalogue.append(
            {
                "term": term,
                "active_events": _active(forcing),
                "capacities": capacities,
                "forcing_rank": rank,
                "decision": reason,
            }
        )

    def family(keys):
        cols = [origin] + [columns[k] for k in keys]
        return {
            "terms": [initial_term, *(spec(k) for k in keys)],
            "active_events": sorted({e for c in cols for e in _active(c)}),
            "forcing_rank": _rank(cols),
        }

    # All eligible first-step families add one forcing and the same two gains.
    # Prefer simpler monomials, then more fitting events, then declared names.
    eligible.sort(key=lambda k: (len(k), -len(_active(columns[k])), k))
    advanced = eligible[:2]
    families = {f"edit-{i}": family([k]) for i, k in enumerate(advanced, 1)}
    history.append(
        {
            "action": "nominate_minimal",
            "eligible": len(eligible),
            "advanced": list(families),
        }
    )
    followup = None
    if len(advanced) == 2:
        union = family(advanced)
        independent = union["forcing_rank"]["rank"] == len(union["terms"])
        if independent:
            followup = union | {
                "id": "edit-3",
                "trigger": "no_first_stage_fitting_admission",
            }
        history.append(
            {
                "action": "reserve_joint_if_needed",
                "independent": independent,
                "forcing_rank": union["forcing_rank"],
            }
        )
    return {
        "families": families,
        "followup": followup,
        "trace": history,
        "witnesses": witnesses,
        "catalogue": catalogue,
    }
