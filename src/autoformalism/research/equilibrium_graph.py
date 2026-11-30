"""Derive editable first-order relaxation roles from an archived candidate."""

from __future__ import annotations

import ast
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from autoformalism.expressions import RestrictedParser
from autoformalism.schemas import CandidateModel
from autoformalism.schemas.candidate import (
    ConstraintEnforcement,
    ConstraintKind,
    ParameterDomain,
)


def _names(values: Iterable[str], field: str) -> set[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ValueError(f"{field} requires a collection of channel identifiers")
    names = set(values)
    if any(not isinstance(name, str) or not name.isidentifier() for name in names):
        raise ValueError(f"{field} requires valid channel identifiers")
    return names


@dataclass(frozen=True)
class Relaxation:
    """A scalar direct drive and optional nonnegative literal production floor."""

    source: str
    time_constant: str
    fixed_level: float | None = None


def _lag(expr: ast.expr, state: str) -> Relaxation | None:
    match expr:
        case ast.BinOp(
            left=ast.BinOp(left=drive, op=ast.Sub(), right=ast.Name(id=y)),
            op=ast.Div(),
            right=ast.Name(id=tau),
        ) if y == state:
            pass
        case _:
            return None
    floor = None
    match drive:
        case ast.Name(id=u):
            pass
        case ast.Call(func=ast.Name(id="max"), args=args):
            match args:
                case [ast.Constant(value=level), ast.Name(id=u)] | [
                    ast.Name(id=u),
                    ast.Constant(value=level),
                ] if type(level) in (float, int) and isfinite(level) and level >= 0:
                    floor = float(level)
                case _:
                    return None
        case _:
            return None
    return Relaxation(u, tau, floor) if len({state, u, tau}) == 3 else None


def parse_relaxation(rhs: str, state: str) -> Relaxation | None:
    """Recognize (u-y)/tau or (max(b,u)-y)/tau after grammar validation.

    The caller separately checks the parameter domain and source permissions.
    Unsafe syntax raises the restricted parser's ModelValidationError.
    """
    parsed = RestrictedParser().parse(rhs, location=f"equilibrium_role:{state}")
    return _lag(parsed.tree.body, state)


def graph_from_candidate(
    candidate: dict | CandidateModel,
    *,
    nonnegative_channels: Iterable[str],
    available_sources: Iterable[str],
    protected_states: Iterable[str] = (),
    initialization_sources: Iterable[str] = (),
) -> dict[str, dict]:
    """Expose positive input-to-state lags in the normalized candidate grammar.

    All channel identifiers use the candidate namespace. Supplied metadata
    declares public domains and causal permissions; sample signs never extend
    those permissions. Hard conservation and explicitly protected states are
    ineligible. Changes to latent initialization need independent authorization.
    """
    model = CandidateModel.model_validate(candidate)
    nonnegative = _names(nonnegative_channels, "nonnegative_channels")
    available = _names(available_sources, "available_sources")
    initial = _names(initialization_sources, "initialization_sources")
    protected = _names(protected_states, "protected_states") | {
        c.subject
        for c in model.constraints
        if c.kind == ConstraintKind.CONSERVATION
        and c.enforcement == ConstraintEnforcement.HARD
    }
    domains = {p.name: p.domain for p in model.parameters}
    states = {s.name: s.kind.value for s in model.states}
    processes = {p.name for p in model.processes}
    if (states.keys() & processes) or (
        domains.keys() & (states.keys() | processes | available)
    ):
        raise ValueError("Ambiguous parameter, state, process or source names")
    equations = [(e.state, "differential", e.rhs) for e in model.state_equations]
    equations.extend((p.name, "algebraic", p.expression) for p in model.processes)
    parser = RestrictedParser()
    graph = {}
    for name, equation_kind, rhs in equations:
        parsed = parser.parse(rhs, location=f"equilibrium_role:{name}")
        dependencies = set(parsed.symbols) - domains.keys()
        sources = (dependencies & available) - {name}
        slot = {
            "kind": equation_kind,
            "variable_kind": states.get(name, "algebraic"),
            "nonnegative": name in nonnegative,
            "dependencies": sorted(dependencies),
            "sources": sorted(sources),
            "pulse_sources": sorted(sources & initial),
            "active": "other",
        }
        lag = _lag(parsed.tree.body, name)
        if name in protected:
            slot["kind"] = "protected"
        elif (
            equation_kind == "differential"
            and lag is not None
            and lag.source in sources
            and lag.source in nonnegative
            and name in nonnegative
            and domains.get(lag.time_constant) == ParameterDomain.POSITIVE
        ):
            slot.update(
                kind="relaxation", active="zero", time_constant=lag.time_constant
            )
            if lag.fixed_level is not None:
                slot.update(active="fixed", fixed_level=lag.fixed_level)
        graph[name] = slot
    return graph
