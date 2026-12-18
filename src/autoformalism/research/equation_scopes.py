"""Trace candidate coefficient blocks through a fitted system of equations.

Reachability is an upper bound on influence. Even a live path can have zero
sensitivity along the measured trajectories, or cancel another live path.
"""

from __future__ import annotations

from collections import defaultdict, deque
from math import isfinite

from autoformalism.research import coupled_blocks
from autoformalism.research.structural_span import Family

_Paths = dict[str, dict[str, list[str]]]


def _paths(sources: dict[str, list[str]]) -> _Paths:
    """Find a shortest directed witness per pair, breaking ties by name."""
    consumers = {name: [] for name in sources}
    for name in sorted(sources):
        for source in sources[name]:
            if source in consumers:  # external inputs have no equation to edit
                consumers[source].append(name)
    result = {}
    for start in sorted(sources):
        reached = {start: [start]}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for child in consumers[node]:
                if child not in reached:
                    reached[child] = [*reached[node], child]
                    queue.append(child)
        result[start] = reached
    return result


def _cycle(name: str, sources: dict[str, list[str]], paths: _Paths) -> list[str]:
    """Return the feedback component, including singleton self-dependence."""
    members = sorted(other for other in paths[name] if name in paths[other])
    return members if len(members) > 1 or name in sources[name] else []


def _outputs(owners: tuple[str, ...], targets: list[str], paths: _Paths) -> dict:
    """Combine reachability for all equations that share a coefficient."""
    witnesses = {}
    for target in targets:
        choices = [paths[n][target] for n in owners if target in paths[n]]
        if choices:
            witnesses[target] = min(choices, key=lambda p: (len(p), p))
    return {"targets": list(witnesses), "paths": witnesses}


def _partition(family: Family, free: list[str]) -> tuple[dict, set[str]]:
    """Group free coefficients by all equation owners, excluding initializers."""
    initial = set().union(*map(coupled_blocks._names, family.initial.values()))
    initial.intersection_update(family.parameters)
    owners = defaultdict(list)
    for name in sorted(family.equations):
        for key in coupled_blocks._names(family.equations[name]):
            owners[key].append(name)
    groups = defaultdict(list)
    for key in sorted(set(free) - initial):
        if not owners[key]:
            raise ValueError("Coefficient has no known owner")
        groups[tuple(owners[key])].append(key)
    return groups, initial


def _describe(spec: dict, fit: dict, free: list[str]) -> dict:
    """Bind both graph views to the same verified model and parameter mask."""
    family = coupled_blocks._verified(spec, fit, free)
    declared = spec["graph"]["sources"]
    active = fit["effective_sources"]
    if (
        not family.targets
        or not all(
            type(s) in (int, float) and isfinite(s) and s > 0
            for s in fit["scales"].values()
        )
        or any(
            not isinstance(deps, list) or len(deps) != len(set(deps))
            for deps in declared.values()
        )
    ):
        raise ValueError("Malformed sources or target scales")
    groups, initial = _partition(family, free)
    paths, possible = _paths(active), _paths(declared)

    def scope(owners: tuple[str, ...]) -> dict:
        candidate = _outputs(owners, family.targets, possible)
        return {
            "keys": groups.get(owners, []),
            **_outputs(owners, family.targets, paths),
            "possible_targets": candidate["targets"],
            "possible_paths": candidate["paths"],
        }

    equations = {}
    for name in sorted(family.equations):
        role = "observed" if name in family.targets else "latent"
        kind = "dynamics" if name in family.rules else "algebraic"
        equations[name] = {
            "role": f"{role}_{kind}",
            "sources": sorted(declared[name]),
            "active_sources": sorted(active[name]),
            "inactive_sources": sorted(set(declared[name]) - set(active[name])),
            "cycle": _cycle(name, active, paths),
            "possible_cycle": _cycle(name, declared, possible),
            **scope((name,)),
        }
    return {
        "status": "ready",
        "reason": "",
        "equations": equations,
        "shared": [
            {"owners": list(names), **scope(names)}
            for names in sorted(groups)
            if len(names) > 1
        ],
        "fixed": sorted(set(family.parameters) - set(free)),
        "initial": sorted(initial),
    }


def describe(spec: dict, fit: dict, free: list[str]) -> dict:
    """Return structural candidates for sensitivity testing, without ranking.

    Each free, non-initializer coefficient belongs to exactly one block. Paths
    use dependencies after symbolic simplification at the fitted vector.
    Possible paths use declared edges, including ones that may stay disabled
    under the optimizer mask. Neither path set certifies a numerical effect.
    """
    try:
        return _describe(spec, fit, free)
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        ArithmeticError,
        RuntimeError,
        IndexError,
    ):
        return {
            "status": "withheld",
            "reason": "Missing or inconsistent fit, equation graph or optimizer mask",
            "equations": {},
            "shared": [],
            "initial": [],
            "fixed": [],
        }
