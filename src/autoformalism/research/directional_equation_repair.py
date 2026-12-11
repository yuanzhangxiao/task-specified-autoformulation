"""Repair a fitted exogenous source term while freezing the downstream equations."""

from __future__ import annotations

from copy import deepcopy
from itertools import combinations, pairwise

import numpy as np

from autoformalism.research import freeze_candidates as fc
from autoformalism.research.pathway_family_screen import _structure
from autoformalism.research.public_signal_equations import Term


def _edit_menu(parent: dict, target: str, source: str) -> list[Term]:
    """Add one analytic forcing term independent of the reviewed intervention."""
    supplied = [s for s in parent["supplied"] if s != source]
    menu = [Term("level", (s,)) for s in supplied]
    menu += [Term("square", (s,)) for s in supplied]
    menu += [Term("product", pair) for pair in combinations(supplied, 2)]
    present = {fc._term(p) for p in parent["terms"][target]}
    present |= {
        Term("product", t.channels[::-1]) for t in present if t.kind == "product"
    }
    return [t for t in menu if t not in present]


def _deletions(parent: dict, target: str, source: str) -> list[Term]:
    """Omit one term while preserving the reviewed source and declared rate edges."""
    required = {
        a
        for route in parent.get("pathway_routes", [])
        for a, b in pairwise(route["path"])
        if b == target
    }
    base = [fc._term(p) for p in parent["terms"][target]]
    choices = []
    for j, term in enumerate(base):
        remaining = {
            channel
            for i, t in enumerate(base)
            if i != j and t.kind != "increment"
            for channel in t.channels
        }
        if source not in term.channels and required <= remaining:
            choices.append(term)
    return choices


def _check(
    parent: dict,
    rows: list[dict],
    source: str,
    target: str,
    expected_sign: int | None,
    minimum_gain: float,
) -> int:
    """Check the grammar for an exact gain-times-integrated-input target response."""
    targets, supplied = fc._inventory(rows)
    if source not in supplied or target not in targets:
        raise ValueError("Repair expects a supplied source and observed target")
    if (
        (expected_sign is not None and type(expected_sign) is not int)
        or expected_sign not in (None, 1, -1)
        or not np.isfinite(minimum_gain)
        or minimum_gain < 0
    ):
        raise ValueError(
            "Expected signed direction or unrestricted fit and finite gain floor"
        )
    if expected_sign is None and minimum_gain != 0:
        raise ValueError("An unrestricted fit cannot have a gain floor")
    if not parent.get("fitted") or _structure(parent, targets, supplied) is None:
        raise ValueError("Unsupported fitted parent grammar or training inventory")
    if not np.isfinite(fc._coefs(parent)).all():
        raise ValueError("Fitted parent coefficients must be finite")
    terms = [fc._term(p) for p in parent["terms"][target]]
    source_term = Term("level", (source,))
    if [t for t in terms if source in t.channels] != [source_term]:
        raise ValueError(
            "Repair requires one direct source level and no parallel source term"
        )
    if any(set(t.channels) - set(supplied) for t in terms):
        raise ValueError("Unsupported target equation with generated state feedback")
    return terms.index(source_term)


def prepare_repair(
    parent: dict,
    *,
    target: str,
    added_term: dict | None = None,
    removed_term: dict | None = None,
) -> dict:
    """Expose a repair support for pre-fit screening."""
    candidate = deepcopy(parent)
    terms = candidate["terms"][target]
    if removed_term is not None:
        if added_term is not None:
            raise ValueError("Only one term may be added or removed")
        match = [
            i for i, p in enumerate(terms) if fc._term(p) == fc._term(removed_term)
        ]
        if len(match) != 1:
            raise ValueError("The removed term must occur exactly once in the target")
        terms.pop(match[0])
    if added_term is not None:
        terms.append(fc._item(fc._term(added_term)))
    for p in terms:
        p.pop("coefficient", None)
    candidate.pop("optimizer_nfev", None)
    candidate.pop("interval_score", None)
    candidate.update(
        fitted=False,
        revision={
            "parent": parent.get("id", fc._id(parent)),
            "target": target,
            "added_term": deepcopy(added_term),
            "removed_term": deepcopy(removed_term),
        },
    )
    return candidate | {"id": fc._id(candidate)}


def _solve(
    design: np.ndarray,
    response: np.ndarray,
    index: int,
    sign: int | None,
    floor: float,
) -> np.ndarray:
    """Solve a full-rank least-squares problem with one optional half-space bound."""
    coefs = fc._least_squares(design, response)
    if sign is not None and sign * coefs[index] < floor:
        # At an infeasible unconstrained optimum the unique constrained minimum is
        # on the boundary. Solve all remaining coordinates there in one linear fit.
        coefs[index] = sign * floor
        free = np.arange(len(coefs)) != index
        if np.any(free):
            coefs[free] = fc._least_squares(
                design[:, free], response - coefs[index] * design[:, index]
            )
    return coefs


def nominate_repairs(
    parent: dict,
    rows: list[dict],
    *,
    source: str,
    target: str,
    expected_sign: int,
    minimum_gain: float = 0.0,
    finalists: int = 2,
) -> list[dict]:
    """Rank omissions and additions on alternating whole training events.

    Prefer more folds strictly inside the signed half-space, then lower mean error
    on each fold's held-out intervals. Reserve at most one slot per edit class.
    """
    index = _check(parent, rows, source, target, expected_sign, minimum_gain)
    if expected_sign is None:
        raise ValueError("Nomination requires a reviewed source direction")
    if len(rows) < 2 or finalists < 1:
        raise ValueError(
            "Expected at least two training events and a positive shortlist"
        )
    menu = _edit_menu(parent, target, source)
    base = [fc._term(p) for p in parent["terms"][target]]
    designs = [
        fc._training_design([r], target, base + menu)
        for r in sorted(rows, key=lambda r: r["id"])
    ]
    columns = list(range(len(base)))
    supports = [("add", t, [*columns, j]) for j, t in enumerate(menu, len(base))]
    supports += [
        ("remove", t, [i for i in columns if i != base.index(t)])
        for t in _deletions(parent, target, source)
    ]
    best = {}
    for order, (action, term, cols) in enumerate(supports):
        errors, gains = [], []
        source_index = cols.index(index)
        for fold in (0, 1):
            train = designs[fold::2]
            try:
                coef = _solve(
                    np.vstack([x[:, cols] / np.sqrt(len(y)) for x, y in train]),
                    np.concatenate([y / np.sqrt(len(y)) for _, y in train]),
                    source_index,
                    expected_sign,
                    minimum_gain,
                )
            except (ValueError, np.linalg.LinAlgError):
                break
            gains.append(float(coef[source_index]))
            errors.extend(
                float(np.mean((x[:, cols] @ coef - y) ** 2))
                for x, y in designs[1 - fold :: 2]
            )
        if len(errors) == len(rows) and np.isfinite(errors).all():
            interior = sum(expected_sign * g > minimum_gain for g in gains)
            loss = float(np.mean(errors))
            rank = (-interior, loss, order)
            if action not in best or rank < best[action][0]:
                best[action] = (
                    rank,
                    {
                        "added_term": fc._item(term) if action == "add" else None,
                        "removed_term": fc._item(term) if action == "remove" else None,
                        "fitting_event_cv_interval_mse": loss,
                        "fold_source_gains": gains,
                    },
                )
    return [record for _, record in sorted(best.values())[:finalists]]


def _rollout_residual(model: dict, rows: list[dict], scales: np.ndarray) -> np.ndarray:
    """Concatenate joint prediction errors with equal target and event weights."""
    blocks = []
    for row in rows:
        pred = fc.forecast(model, row["time"], fc._initial(row), row["supplied"])
        error = np.column_stack([pred[t] - row["targets"][t] for t in model["targets"]])
        weight = np.sqrt(error.size * len(rows))
        blocks.append((error / (weight * scales)).ravel())
    return np.concatenate(blocks)


def fit_repair(
    parent: dict,
    rows: list[dict],
    *,
    source: str,
    target: str,
    expected_sign: int | None,
    minimum_gain: float = 0.0,
    added_term: dict | None = None,
    removed_term: dict | None = None,
) -> dict:
    """Exactly profile the targeted coefficients against every jointly forecast output.

    The target receives only exogenous signals. Altering its forcing or displacement
    coefficients leaves the state matrix fixed, including downstream feedback loops.
    Consequently even the downstream rollouts are affine in these coefficients.
    Their unit responses under the original simulator form the least-squares design.
    """
    _check(parent, rows, source, target, expected_sign, minimum_gain)
    if added_term is not None and fc._term(added_term) not in _edit_menu(
        parent, target, source
    ):
        raise ValueError(
            "Requested edit is outside the single-term source-independent grammar"
        )
    if removed_term is not None and fc._term(removed_term) not in _deletions(
        parent, target, source
    ):
        raise ValueError("Requested deletion is absent or would break a source route")
    rows = sorted(rows, key=lambda r: r["id"])
    model = prepare_repair(
        parent, target=target, added_term=added_term, removed_term=removed_term
    )
    model["fitted"] = True
    terms = model["terms"][target]
    index = [fc._term(p) for p in terms].index(Term("level", (source,)))
    scales = fc._scales(rows, model["targets"])
    for p in terms:
        p["coefficient"] = 0.0
    intercept = _rollout_residual(model, rows, scales)
    columns = []
    for p in terms:
        p["coefficient"] = 1.0
        columns.append(_rollout_residual(model, rows, scales) - intercept)
        p["coefficient"] = 0.0
    design = np.column_stack(columns)
    coefs = _solve(design, -intercept, index, expected_sign, minimum_gain)
    for p, c in zip(terms, coefs, strict=True):
        p["coefficient"] = float(c)
    replay = _rollout_residual(model, rows, scales)
    if not np.allclose(replay, intercept + design @ coefs, rtol=1e-7, atol=1e-8):
        raise ValueError("Original joint rollout disagrees with the affine profile")
    model["revision"].update(
        method="single-equation affine rollout profile",
        expected_sign=expected_sign,
        minimum_gain=minimum_gain,
        source=source,
        source_gain=float(coefs[index]),
        mean_training_nmse=float(replay @ replay),
        full_panel_rollouts=len(terms) + 2,
    )
    return model | {"optimizer_nfev": 0}
