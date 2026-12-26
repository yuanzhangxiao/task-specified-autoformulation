"""Typed scientific operators. Only the public role declarations enter here."""

from __future__ import annotations

from dataclasses import dataclass
from graphlib import TopologicalSorter
from itertools import permutations, product
from math import perm

from autoformalism.research import formal_task as ft
from scripts.graph_release.topology import Graph
from scripts.pathway_assessment.specification import Obligation, compile_task

from .generation import Axis, Build, Hypothesis, Settings, generate
from .lag import Cascade


@dataclass(frozen=True)
class Grammar:
    terms: tuple[Axis, ...]
    connect: Build


@dataclass(frozen=True)
class Program:
    """All admissible structural settings and answers within this grammar."""

    task: ft.Task
    requirements: tuple[Obligation, ...]
    bank: tuple[Hypothesis, ...]
    axes: tuple[Axis, ...]


def toggle(name: str) -> Axis:
    return Axis(name, ("off", "on"))


def act(name: str, delayed: bool) -> Axis:
    base, alt = ("lag", "direct") if delayed else ("direct", "lag")
    return Axis(name, ("off", base), (alt, "both"))


def _links(specs: list[tuple[str, str, str]]) -> Graph:
    states, edges = set(), set()
    for source, dest, kind in specs:
        if kind in ("both", "direct"):
            edges.add((source, dest))
        if kind in ("both", "lag"):
            z = f"@filter/{source}/{dest}"
            states.add(z)
            edges.update(((source, z), (z, dest)))
    return Graph(frozenset(states), frozenset(edges))


def path_layout(task: ft.Task) -> tuple[tuple[str, ...], list[tuple[str, str, bool]]]:
    """Build acyclic target dependencies. Other topologies need a coupled solver."""
    targets = task.names("targets")
    parents = {y: [] for y in targets}
    lag = set()
    for m in task.mechanisms:
        if not isinstance(m, ft.Path):
            raise ValueError("Unknown response grammar")
        if m.source in parents and m.source not in parents[m.target]:
            parents[m.target].append(m.source)
        if m.kind != "path":
            lag.add((m.source, m.target))
    order = tuple(TopologicalSorter(parents).static_order())
    drivers = task.names("external_inputs") + task.names("auxiliaries")
    ports = [(s, y, (s, y) in lag) for y in order for s in drivers + parents[y]]
    return order, ports


def _paths(task: ft.Task) -> Grammar:
    _, ports = path_layout(task)
    query = {(m.source, m.target) for m in task.mechanisms}
    aux = set(task.names("auxiliaries"))
    axes = tuple(
        act(f"{s}/{y}", delayed)
        for s, y, delayed in ports
        if s not in aux or (s, y) in query
    )

    def build(p):
        return _links([(s, y, p.get(f"{s}/{y}", "both")) for s, y, _ in ports]), {}

    return Grammar(axes, build)


def cascade(task: ft.Task, m: ft.Removal) -> Cascade:
    # The constant term is available even if no external port is enabled.
    shared = (
        "@constant",
        *(x for x in task.names("auxiliaries") if x != m.baseline),
        *task.names("external_inputs"),
    )
    return Cascade(m.source, m.measured_rate or "@loss", m.stock, shared)


def _removal(task: ft.Task, m: ft.Removal, key: str) -> Grammar:
    if set(task.names("targets")) != {
        x for x in [m.source, m.stock, m.measured_rate] if x
    }:
        raise ValueError("Additional targets require a separate joint law")
    inputs = task.names("external_inputs")
    c = cascade(task, m)
    aux = [x for x in task.names("auxiliaries") if x != m.baseline]
    for f in task.mechanisms:
        if isinstance(f, ft.Path):
            if f.source not in inputs or f.target not in (c.stock, c.regulator):
                raise ValueError("Unsupported additional pathway with regulated loss")
            if f.target == c.regulator and f.kind == "delayed_path":
                raise ValueError("Need a driver filter upstream of the regulator")
    axes = (
        tuple(toggle("regulator/" + u) for u in inputs)
        + tuple(
            act(
                "stock/" + u,
                any(
                    isinstance(f, ft.Path)
                    and f.source == u
                    and f.target == m.stock
                    and f.kind == "delayed_path"
                    for f in task.mechanisms
                ),
            )
            for u in inputs
        )
        + c.axes(substitutes=c.shared[1:])
    )

    def build(p):
        parents = (
            {x for x in inputs if p["regulator/" + x] == "on"}
            | set(aux)
            | {"@constant"}
        )
        # The parallel state must inherit exactly the active upstream terms.
        active = Cascade(
            c.regulator,
            c.loss,
            c.stock,
            tuple(s for s in c.shared if s in parents or p["slow"] == "other/" + s),
        )
        g = active.route(p)
        edges = {(s, c.regulator) for s in parents} | {
            (m.baseline, c.loss),
            (c.loss, c.stock),
        }
        edges.update((x, c.stock) for x in aux)
        g = (
            g
            | Graph(edges=frozenset(edges))
            | _links([(s, c.stock, p["stock/" + s]) for s in inputs])
        )
        return g, {key: p["slow"] == "serial"}

    return Grammar(axes, build)


def _feedback(m: ft.Feedback, key: str) -> Grammar:
    def build(p):
        e = set()
        if p["instant"] == "on":
            e.add((m.source, m.target))
        if p["loop"] != "off":
            e.update(
                (
                    (m.source, "@first"),
                    ("@first", "@second"),
                    ("@first", m.target),
                    ("@second", m.target),
                )
            )
            if p["loop"] in ("linear", "nonlinear"):
                e.add(("@second", "@first"))
        return Graph(frozenset({"@first", "@second"}), frozenset(e)), {
            key: p["loop"] == "nonlinear"
        }

    return Grammar(
        (
            toggle("instant"),
            Axis("loop", ("off", "nonlinear"), ("linear", "forward", "chain")),
        ),
        build,
    )


def bindings(
    task: ft.Task, m: ft.Balance, limit: int = 4096
) -> tuple[ft.Assignment, ...]:
    """Enumerate assignments if scientific roles were deliberately left unbound."""
    if m.roles:
        return (m.roles,)
    drivers = task.names("external_inputs")
    aux = task.names("auxiliaries")
    if len(drivers) != 3 or len(aux) > 2:
        raise ValueError(
            "Unassigned balance requires three drivers and up to two proxies"
        )
    if perm(len(drivers), 3) * perm(2, len(aux)) > limit:
        raise ValueError("Unassigned role capacity exceeded")
    proxies = tuple(dict.fromkeys(permutations([*aux, *([None] * (2 - len(aux)))])))
    return tuple(
        ft.Assignment(
            transport=t,
            source_driver=s,
            exchange_driver=e,
            source_auxiliary=a,
            exchange_auxiliary=b,
        )
        for (t, s, e), (a, b) in product(permutations(drivers), proxies)
    )


def assigned(p: Settings, a: ft.Assignment) -> Settings:
    """A free single proxy can occupy either of two mathematical ports."""
    if "bound" not in p:
        return p
    left = "bound" if a.source_auxiliary else "unbound"
    right = "bound" if a.exchange_auxiliary else "unbound"
    return p | {"source": p[left], "exchange": p[right]}


def _balance(task: ft.Task, m: ft.Balance, key: str) -> Grammar:
    roles = bindings(task, m)

    def axis(s, has_proxy):
        return Axis(
            s,
            ("off", "lag"),
            ("current", "proxy", "combined") if has_proxy else ("current",),
        )

    # When a single proxy is unbound, index its allocation by the assignment
    # and compile the available option only for its occupied role.
    one_proxy = not m.roles and len(task.names("auxiliaries")) == 1
    axes = (
        Axis("binding", tuple(str(i) for i in range(len(roles)))),
        toggle("transport"),
        axis(
            "bound" if one_proxy else "source", one_proxy or roles[0].source_auxiliary
        ),
        axis(
            "unbound" if one_proxy else "exchange",
            not one_proxy and roles[0].exchange_auxiliary,
        ),
    )

    def build(p):
        a = roles[int(p["binding"])]
        p = assigned(p, a)
        links = []
        if p["transport"] == "on":
            links.append((a.transport, m.target, "direct"))
        for role, driver, extra in (
            ("source", a.source_driver, a.source_auxiliary),
            ("exchange", a.exchange_driver, a.exchange_auxiliary),
        ):
            if p[role] in ("current", "lag", "combined"):
                links.append(
                    (driver, m.target, "direct" if p[role] == "current" else "lag")
                )
            if p[role] in ("proxy", "combined"):
                links.append((extra, m.target, "direct"))
        ok = p["transport"] == "on" and all(
            p[k] in ("lag", "proxy", "combined") for k in ("source", "exchange")
        )
        return _links(links) | Graph(states=frozenset({m.target})), {key: ok}

    return Grammar(axes, build)


def _storage(
    task: ft.Task, m: ft.Storage, key: str, rules: tuple[Obligation, ...]
) -> Grammar:
    banned = [next(iter(r.facts)).source for r in rules if r.forbid]
    axes = (toggle("inlet"), Axis("outlet", ("blocked", "threshold"), ("linear",)))
    if m.upstream:
        axes += (
            toggle("second"),
            Axis("transfer", ("off", "equal"), ("attenuated",)),
            Axis("upper", ("threshold",), ("linear",)),
        )
    axes += tuple(toggle("extra/" + name) for name in banned)

    def build(p):
        sink = m.target
        states = {sink}
        e = set()
        initial = {(sink, sink)}
        ok = p["outlet"] == "threshold"
        if ok:
            e.add((m.local.threshold, sink))
        if p["inlet"] == "on":
            e.update(((m.local.inflow, sink), (m.local.area, sink)))
        if m.upstream:
            source = m.upstream
            states.add("@upper")
            initial.add((source.initial, "@upper"))
            if p["second"] == "on":
                e.update(((source.inflow, "@upper"), (source.area, "@upper")))
            if p["upper"] == "threshold":
                e.add((source.threshold, "@upper"))
            if p["transfer"] != "off":
                e.update((("@upper", sink), (source.area, sink), (m.local.area, sink)))
            ok = ok and p["upper"] == "threshold" and p["transfer"] == "equal"
        for x in banned:
            if p["extra/" + x] != "on":
                continue
            if x in task.names("external_inputs"):
                e.update(((x, sink), (m.local.area, sink)))
            elif p["outlet"] != "blocked":
                e.add((x, sink))
        return Graph(frozenset(states), frozenset(e), frozenset(initial)), {key: ok}

    return Grammar(axes, build)


def compile_program(task: ft.Task, *, limit: int = 4096) -> Program:
    """No benchmark labels, task identifiers or observed outcomes are available."""
    rules = compile_task(task)
    special = [
        (i, m) for i, m in enumerate(task.mechanisms, 1) if not isinstance(m, ft.Path)
    ]
    if not special:
        x = _paths(task)
    elif len(special) == 1:
        i, m = special[0]
        key = f"mechanism/{i}/{m.kind}"
        if isinstance(m, ft.Removal):
            x = _removal(task, m, key)
        elif isinstance(m, ft.Feedback):
            x = _feedback(m, key)
        elif isinstance(m, ft.Balance):
            x = _balance(task, m, key)
        elif isinstance(m, ft.Storage):
            x = _storage(task, m, key, rules)
        else:
            raise ValueError("Unsupported predicate")
    else:
        raise ValueError("No multi-process assembly rule")
    return Program(
        task, rules, generate(x.terms, rules, x.connect, limit=limit), x.terms
    )
