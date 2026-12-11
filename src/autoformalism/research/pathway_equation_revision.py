"""Rank one-term equation revisions while retaining the parent's public paths."""

from itertools import combinations_with_replacement

import numpy as np

from autoformalism.research import freeze_candidates as model


def nominate(
    parent: dict, rows: list[dict], target: str, *, finalists: int
) -> list[dict]:
    """Rank extra squares and products by interval error on disjoint fitting events.

    The feature is evaluated on supplied signals at the current physical time.
    Differential target trajectories are used only to estimate the equation
    coefficients on training data; closed-loop forecast accuracy is checked later.
    """
    targets, supplied = model._inventory(rows)
    if target not in targets or finalists < 1 or len(rows) < 2:
        raise ValueError("Expected a declared target and two or more fitting events")
    rows = sorted(rows, key=lambda r: r["id"])
    equations = {
        name: [model._item(model._term(t)) for t in terms]
        for name, terms in parent["terms"].items()
    }
    terms = [model._term(t) for t in equations[target]]
    menu = [
        model.scalar.Term("square", (a,))
        if a == b
        else model.scalar.Term("product", (a, b))
        for a, b in combinations_with_replacement(supplied, 2)
    ]
    # Each model has the same parent support and gains exactly one coefficient.
    designs = [
        model._training_design([r], target, [*terms, *menu], parent["memory"])
        for r in rows
    ]
    losses = []
    for j, form in enumerate(menu, start=len(terms)):
        columns = [*range(len(terms)), j]
        errors = []
        for parity in (0, 1):
            train = designs[parity::2]
            try:
                coef = model._least_squares(
                    np.vstack([x[:, columns] / np.sqrt(len(y)) for x, y in train]),
                    np.concatenate([y / np.sqrt(len(y)) for _, y in train]),
                )
            except ValueError:
                break
            errors.extend(
                float(np.mean((x[:, columns] @ coef - y) ** 2))
                for x, y in designs[1 - parity :: 2]
            )
        if len(errors) == len(rows):
            losses.append((float(np.mean(errors)), j, form))
    results = []
    for loss, _, form in sorted(losses)[:finalists]:
        candidate = {
            "terms": equations | {target: [*equations[target], model._item(form)]},
            "targets": targets,
            "supplied": supplied,
            "memory": parent["memory"],
            "pathway_routes": parent.get("pathway_routes", []),
            "fitted": False,
            "interval_score": loss,
            "revision": {
                "target": target,
                "added_term": model._item(form),
                "fitting_event_cv_interval_mse": loss,
            },
        }
        results.append(candidate | {"id": model._id(candidate)})
    return results
