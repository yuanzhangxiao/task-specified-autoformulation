"""Bounded positional graph rewrites. No scientific text enters this search."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import fit
from .graph import Flow, Model, from_sketch
from .integrate import Data, shape
from .public import Brief
from .questions import FUNCTIONS, SKETCHES

FILTERS = (
    "lag",
    "parallel",
    "shape_drive",
    "shape_relay",
    "shape_fast",
    "shape_parallel",
    "gate",
    "gate_parallel",
    "damping",
    "composed",
)
COUPLED = (
    "return",
    "relay_return",
    "nonlinear_return",
    "linked",
    "transfer",
    "depletion",
)
POLICIES = ("F", "D", "H")


@dataclass(frozen=True)
class Option:
    label: str
    model: Model
    start: int
    origin: str = "algorithm"


def _lag(values: np.ndarray, data: Data) -> np.ndarray:
    """Cheap exponential averaging at a data-derived rate, within each event."""
    b = data.mesh.batch
    a = np.exp(-fit.rate(data) * b.delta)
    seq = np.empty_like(values)
    prev = 0.0
    for i in range(len(a)):
        if b.reset[i]:
            prev = values[i]
        prev = a[i] * prev + (1 - a[i]) * values[i]
        seq[i] = prev
    return seq


def _align(y: np.ndarray, v: np.ndarray, basis: np.ndarray) -> float:
    """Squared alignment beyond the span of existing level predictors."""
    a = v - basis @ (basis.T @ v)
    b = y - basis @ (basis.T @ y)
    den = (a @ a) * (b @ b)
    return 0.0 if den <= 1.0e-24 else float((a @ b) ** 2 / den)


def _pick(raw, residual, factor, basis):
    """Choose a nonlinear response factor before any ODE trial."""
    return max(
        FUNCTIONS[1:],
        key=lambda s: _align(residual, shape(s, raw, 0.5, np) * factor, basis),
    )


def preferences(brief: Brief, data: Data, parent: np.ndarray | None) -> list[dict]:
    """Use training residuals to order sources and shapes. No forecast fits."""
    b = data.mesh.batch
    outputs = (data.prior + data.reference) * 0.5
    supplied = (b.left + b.right) * 0.5
    lagged = np.asarray([_lag(x, data) for x in supplied])
    descriptors = []
    for i, y in enumerate(brief.y):
        designated = [s for s, t, _ in brief.clauses() if t == y and s in brief.u]
        change = data.reference[i] - data.prior[i]
        residual = change if parent is None else data.reference[i] - parent[i]
        level = outputs[i]
        constant = np.ones((len(level), 1)) / np.sqrt(len(level))
        priority = sorted(
            range(len(brief.u)),
            key=lambda j: (
                brief.u[j] not in designated,
                -max(_align(change, v[j], constant) for v in (supplied, lagged)),
            ),
        )
        j = priority[0]
        driver, h = supplied[j], lagged[j]
        a = np.column_stack((constant, level, driver, h))
        left, singular, _ = np.linalg.svd(a, full_matrices=False)
        q = left[:, singular > 1.0e-10 * singular[0]]
        products = [
            (h * level, "both"),
            (h * level**2, "squared"),
            (h * shape("sat", level, 0.5, np), "saturated"),
            (h * shape("hill", level, 0.5, np), "hill"),
        ]
        rank = [
            k for _, k in sorted(products, key=lambda e: -_align(residual, e[0], q))
        ]
        descriptors.append(
            {
                "y": y,
                "u": brief.u[j],
                "pre": _pick(driver, residual, 1, q),
                "post": _pick(h, residual, 1, q),
                "self": _pick(level, residual, 1, q),
                "product": rank[0],
                "extra": [s for s in designated if s != brief.u[j]],
            }
        )
    used = {s for d in descriptors for s in [d["u"], *d["extra"]]}
    for s in brief.required:
        if s not in used:
            i = max(
                range(len(brief.y)),
                key=lambda j: _align(
                    data.reference[j] - data.prior[j],
                    lagged[brief.u.index(s)],
                    constant,
                ),
            )
            descriptors[i]["extra"].append(s)
    return descriptors


def product(label: str, y: str, z: str) -> tuple[str, tuple]:
    if label == "both":
        return "level", (y, z)
    if label == "squared":
        return "level", (y, y, z)
    return ("sat" if label == "saturated" else "hill"), (y, z)


def construct(brief: Brief, descriptors: list[dict], mode: str) -> Model:
    """Build and screen one mechanistic motif, repeated for each target."""
    if mode not in FILTERS + COUPLED:
        raise ValueError("Unknown motif")
    flows = []
    starts = []

    def add(end, *source, op="level", free=False, also=None):
        effects = (end,) if also is None else (end, also)
        flows.append(Flow(effects, op, source, free))

    multiple = len(descriptors) > 1
    for i, d in enumerate(descriptors):
        y, u, z = d["y"], d["u"], f"z{i + 1}"
        starts.append("signed")
        emit, store = "+" + y, "+" + z
        parallel = mode in {
            "parallel",
            "shape_fast",
            "shape_parallel",
            "gate_parallel",
            "return",
            "nonlinear_return",
            "depletion",
        }
        drivers = [u, *dict.fromkeys(d["extra"])]
        # The same cap applies to coupled outputs. Retain cross terms first.
        if not multiple or not parallel or mode == "depletion":
            add(emit, free=True)
        add("-" + y, y, op=d["self"] if mode == "damping" else "level")
        for s, t, _ in brief.clauses():
            if t == y and s in brief.y:
                add(emit, s, free=True)
        if parallel:
            for s in drivers:
                add(emit, s, free=True)
        if mode in ("transfer", "depletion"):
            # A single signed process appears in two rate equations.
            into = mode == "transfer"
            op, args = product(d["product"], y, z)
            add(emit if into else "-" + y, *args, op=op, also="-" + z)
            if into:
                for s in drivers:
                    add(store, s)
            else:
                add(store)
            if not multiple or into:
                add("-" + z, z)
            starts[-1] = "stock"
            continue
        if mode == "linked" and not multiple:
            starts.append("signed")
            add(emit, "z2", free=True)
            add("+z2", z)
            add("-z2", "z2")
        elif mode in {"gate", "gate_parallel"}:
            add(emit, z, y, free=True)
        else:
            post = mode in {
                "shape_relay",
                "shape_parallel",
                "composed",
                "nonlinear_return",
            }
            add(emit, z, op=d["post"] if post else "level", free=True)
        if mode not in ("return", "nonlinear_return"):
            pre = mode in {"shape_drive", "shape_fast", "composed"}
            for s in drivers:
                add(store, s, op=d["pre"] if pre else "level")
        if mode in ("return", "nonlinear_return", "relay_return", "linked"):
            source = (
                f"z{(i + 1) % len(descriptors) + 1}"
                if mode == "linked" and multiple
                else y
            )
            add(store, source, free=mode in ("relay_return", "linked"))
        add("-" + z, z)
    # When the graph uses all flow slots, remove intercepts before connections.
    if len(flows) > 12:
        for f in list(flows):
            if len(flows) > 12 and not f.factors and f.free:
                flows.remove(f)
    model = Model(tuple(starts), tuple(flows))
    model.validate(brief)
    if model.coupled != (mode in COUPLED):
        raise ValueError("Graph did not realize its declared class")
    return model


def deterministic(brief: Brief, data: Data, parent: np.ndarray | None):
    """Ten slots times two starts in either policy. Share exact work only."""
    descriptors = preferences(brief, data, parent)
    jobs = {}
    for m, label in enumerate((*FILTERS, *COUPLED)):
        graph = construct(brief, descriptors, label)
        for start in (0, 1):
            k = 2 * m + start
            jobs[f"r{k:02}"] = Option(label, graph, start)
    if len({p.model.key for p in jobs.values()}) != 16:
        raise ValueError("Insufficient distinct graph families")
    keys = list(jobs)
    return descriptors, jobs, {"F": keys[:20], "D": keys[:8] + keys[20:]}


def hybrid(brief: Brief, jobs: dict, controls: dict, records: list[dict]):
    """Assign replacements in seed order without seeing any fit or review."""
    selected = controls["D"].copy()
    entries = {}
    seen = {jobs[k].model.key for k in selected}
    decisions = []
    for r in sorted(records, key=lambda d: d["seed"]):
        seed = r["seed"]
        if seed not in SKETCHES:
            continue
        decision = {"seed": seed, "request": r["request"], "status": r["status"]}
        decisions.append(decision)
        if r["status"] != "parsed":
            continue
        try:
            proposal = from_sketch(brief, r["answer"])
        except ValueError as exc:
            decision.update(status="rejected", reason=str(exc))
            continue
        decision["graph"] = proposal.key
        if proposal.key in seen:
            decision["status"] = "duplicate"
            continue
        seen.add(proposal.key)
        decision["status"] = "invited"
        index = 12 + len(entries)
        decision["displaced"] = selected[index : index + 2]
        for start in (0, 1):
            key = f"q{seed}-{start}"
            entries[key] = Option(str(seed), proposal, start, "qwen")
            selected[index + start] = key
    if [d["seed"] for d in decisions] != list(SKETCHES) or len(selected) != 20:
        raise ValueError("Incomplete or repeated sketch set")
    return entries, selected, decisions
