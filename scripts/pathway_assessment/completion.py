"""Complete comparable objections to a mechanism across independent contexts."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from itertools import product
from math import prod

from scripts.graph_release.bayes import Branch

from .inference import Bank, Evidence
from .questions import Labels


def complete(
    registered: Mapping[tuple[str, ...], str],
    compile_branch: Callable[..., Branch],
    *,
    limit: int,
) -> Bank:
    """Cross all declared *independent* axes, retaining registered rows first.

    The caller recompiles every graph, including its predictions. This does not
    assume superposition or allow a changed state to keep its old dynamics.
    Never supply axes where some combinations are scientifically prohibited.
    Abort if the requested product is too large or any pair fails to compile.
    """
    if not registered or len(set(registered.values())) != len(registered):
        raise ValueError("Need distinct registered alternatives")
    if (
        any(
            type(row) is not tuple
            or not row
            or any(not isinstance(k, str) or not k for k in row)
            for row in registered
        )
        or len({len(r) for r in registered}) != 1
    ):
        raise ValueError("Inconsistent axes")
    dimensions = tuple(
        tuple(dict.fromkeys(column)) for column in zip(*registered, strict=True)
    )
    if prod(map(len, dimensions)) > limit:
        raise ValueError("Incomplete product under the declared budget")
    roster = dict(registered)
    for row in product(*dimensions):
        if row not in roster:
            roster[row] = f"completion_{len(roster)}"
    bank = tuple(compile_branch(name, *row) for row, name in roster.items())
    if len({b.name for b in bank}) != len(bank) or any(
        b.name != name for name, b in zip(roster.values(), bank, strict=True)
    ):
        raise ValueError("Could not compile every distinct alternative")
    return bank


def alternatives(evidence: Evidence, labels: Labels) -> dict:
    """Find exact opposite answers with identical registered predictive laws."""
    if len(labels) != len(evidence.names) or any(type(x) is not bool for x in labels):
        raise ValueError("Need complete Boolean labels for this check")
    opposite = {}
    for group in evidence.aliases:
        for i in group:
            opposite[evidence.names[i]] = [
                evidence.names[j] for j in group if labels[j] != labels[i]
            ]
    return {
        "opposite": opposite,
        "every_positive_has_rival": any(labels)
        and all(
            opposite[k]
            for k, present in zip(evidence.names, labels, strict=True)
            if present
        ),
        "every_negative_has_rival": not all(labels)
        and all(
            opposite[k]
            for k, present in zip(evidence.names, labels, strict=True)
            if not present
        ),
    }
