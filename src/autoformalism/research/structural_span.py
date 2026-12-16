"""Outer event spaces for a shared restricted formula on one aligned grid.

Every space includes the common vector. States close under their RHS, so
every aligned stage of a rollout is included, for any shared parameter values.
No observed target after time zero enters this calculation.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from graphlib import TopologicalSorter
from itertools import chain
from operator import mul

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.event_span import Span, basis, direction
from autoformalism.search.topology_compatibility import CompleteTrajectory


def _join(a: Span, b: Span) -> Span:
    if a == b or len(a) == len(a[0]) or len(b) == 1:
        return a
    if len(b) == len(b[0]) or len(a) == 1:
        return b
    return basis(a + b)


def _multiply(a: Span, b: Span) -> Span:
    """Include all cross-products, even when the sampled product vanishes."""
    if len(a) == 1 or len(b) == 1 or max(len(a), len(b)) == len(a[0]):
        return _join(a, b)
    return basis(tuple(map(mul, x, y)) for x in a for y in b)


def _arbitrary(arguments: Iterable[Span]) -> Span:
    """Allow arbitrary values except where every argument must coincide."""
    rows = list(chain.from_iterable(arguments))
    labels = list(zip(*rows, strict=True))
    return basis(tuple(int(x == k) for x in labels) for k in dict.fromkeys(labels))


def _interpret(node: ast.AST, env: dict[str, Span], common: Span) -> Span:
    """Abstract interpretation after restricted parsing and symbol validation."""

    def visit(x):
        return _interpret(x, env, common)

    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Constant):
        return common
    if isinstance(node, ast.UnaryOp):
        return visit(node.operand)
    if isinstance(node, ast.Call):
        return _arbitrary(visit(arg) for arg in node.args)
    if isinstance(node, ast.BinOp):
        left = visit(node.left)
        if isinstance(node.op, ast.Pow):
            # The grammar permits only signed integer literals from -16 to 16.
            power = RestrictedParser._signed_number(node.right)
            if power is None or power < 0:
                return _arbitrary([left])
            result = common
            for _ in range(int(power)):
                result = _multiply(result, left)
            return result
        right = visit(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return _join(left, right)
        if isinstance(node.op, ast.Mult):
            return _multiply(left, right)
        if isinstance(node.op, ast.Div):
            # Covers the guarded reciprocal in the numerical interpreter too.
            return _multiply(left, _arbitrary([right]))
    raise ValueError("Unsupported expression in structural analysis")


def _initial(row: CompleteTrajectory, name: str) -> float:
    if name == "t":
        return row.time[0]
    if name in row.covariates:
        return row.covariates[name]
    for group in (row.inputs, row.auxiliaries, row.targets):
        if name in group:
            return group[name][0]
    raise ValueError("Unknown initial reading")


def _columns(rows: list[CompleteTrajectory], name: str):
    if name == "t":
        return [rows[0].time] * len(rows)
    if name in rows[0].covariates:
        return [(r.covariates[name],) * len(r.time) for r in rows]
    if name not in rows[0].inputs and name not in rows[0].auxiliaries:
        raise ValueError("Forcing must be public throughout the rollout")
    return [r.inputs[name] if name in r.inputs else r.auxiliaries[name] for r in rows]


class Family:
    """Compile the abstract rules once per graph, without fitting coefficients."""

    def __init__(self, spec: dict, targets: list[str]):
        graph = spec["graph"]
        formula = solver.validate_formula(graph, spec["formula"])
        kinds = graph["variable_types"]
        sources = graph["sources"]
        self.rules = graph["initializers"]
        self.targets = targets
        if (
            set(kinds.values()) - {"differential", "algebraic"}
            or set(kinds) != set(sources)
            or set(targets) - set(kinds)
        ):
            raise ValueError("Unsupported graph layout")
        self.forcing = sorted(set(chain.from_iterable(sources.values())) - set(kinds))
        alg = set(kinds) - set(self.rules)
        self.algebraic = list(
            TopologicalSorter(
                {k: sorted(set(sources[k]) & alg) for k in sorted(alg)}
            ).static_order()
        )
        self.readings = set()
        deps = {}
        for k, rule in self.rules.items():
            mode = rule["mode"]
            if (
                mode not in ("observed_initial", "map", "value")
                or rule.get("scope", "shared_training") != "shared_training"
            ):
                raise ValueError("Expected shared initializers or public readings")
            if mode == "observed_initial":
                self.readings.add(rule["channel"])
            self.readings.update(rule.get("public_initials", ()))
            deps[k] = list(rule.get("state_initials", ()))
            if set(deps[k]) - set(self.rules):
                raise ValueError("Unavailable initial state")
        self.initial_order = list(TopologicalSorter(deps).static_order())
        self.parameters = sorted(formula["parameters"])
        if (set(self.parameters) | self.readings) & {"state0_" + s for s in self.rules}:
            raise ValueError("Ambiguous initial symbol")
        parser = RestrictedParser()
        self.equations = {
            k: parser.parse(v, location=k).tree.body
            for k, v in formula["equations"].items()
        }
        self.initial = {
            k: parser.parse(v, location=k).tree.body
            for k, v in formula["initializers"].items()
        }

    def _start(self, rows, common: Span) -> dict[str, Span]:
        env = dict.fromkeys(self.parameters, common)
        for name in self.readings:
            env[name] = basis((*common, direction(_initial(r, name) for r in rows)))
        states = {}
        for k in self.initial_order:
            rule = self.rules[k]
            states[k] = env["state0_" + k] = (
                env[rule["channel"]]
                if rule["mode"] == "observed_initial"
                else _interpret(self.initial[k], env, common)
            )
        return states

    def _close(self, states, forcing, common) -> dict[str, Span]:
        """Grow until invariant. Every nonfinal pass strictly increases rank."""
        env = dict.fromkeys(self.parameters, common) | forcing
        while True:
            env.update(states)
            for key in self.algebraic:
                env[key] = _interpret(self.equations[key], env, common)
            enlarged = {
                key: _join(space, _interpret(self.equations[key], env, common))
                for key, space in states.items()
            }
            if enlarged == states:
                return {k: env[k] for k in self.targets}
            states = enlarged

    def segments(
        self, rows: list[CompleteTrajectory]
    ) -> Iterator[tuple[int, int, dict[str, Span]]]:
        """Yield disjoint post-initial slices, using forcing knots only to their end."""
        if any(r.time != rows[0].time for r in rows):
            raise ValueError("Expected an aligned group")
        n = len(rows)
        common = ((1,) * n,)
        initial = self._start(rows, common)
        inputs = {k: _columns(rows, k) for k in self.forcing}
        forcing = dict.fromkeys(self.forcing, common)
        # Include both endpoints before bounding the first post-initial sample.
        # Intermediate values are linear combinations of adjacent knot columns.
        start = 1
        current = None
        seen = {k: set() for k in inputs}
        for i in range(len(rows[0].time)):
            changed = False
            for name, series in inputs.items():
                if len(forcing[name]) == n:
                    continue
                values = tuple(x[i] for x in series)
                if values in seen[name]:
                    continue
                seen[name].add(values)
                joined = basis((*forcing[name], direction(values)))
                if joined != forcing[name]:
                    forcing[name] = joined
                    changed = True
            if i and (current is None or changed):
                new = self._close(initial, forcing, common)
                if new != current:
                    if current is not None:
                        yield start, i, current
                    current, start = new, i
        if current is not None:
            yield start, len(rows[0].time), current
