"""Offer single-state graph choices *before* fitting an initial model.

This interface sees public channel positions and training rows only.
There is no access to previous equations, fitted trajectories or prose.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from autoformalism.research import (
    common_construction,
    input_contrast_revision,
    integrated_roster,
    revision_rehearsal,
)
from autoformalism.research import (
    trajectory_function_fitting as solver,
)
from autoformalism.staged_topology import content_hash
from scripts import run_integrated_training as joint
from scripts.graph_release import pool
from scripts.graph_release.topology import Graph

from . import screen, search
from .graph import Link


def parents(spec: dict, y: str) -> set[str]:
    """Include paths through algebraic expressions, stopping at each ODE."""
    g = spec["graph"]
    direct, todo, visited = set(), [y], set()
    while todo:
        n = todo.pop()
        if n not in visited:
            visited.add(n)
            direct.update(g["sources"][n])
            todo.extend(
                k for k in g["sources"][n] if g["variable_types"].get(k) == "algebraic"
            )
    return direct


def occupied(spec: dict, y: str, known: set[str]) -> set[str]:
    g = spec["graph"]
    return {
        src
        for z in parents(spec, y) - known
        if g["variable_types"][z] == "differential"
        for src in g["sources"][z]
        if src in known
    }


def partial(
    x: np.ndarray, y: np.ndarray, candidates: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project away the entire existing column space, retaining rank tolerance."""
    norm = np.linalg.norm(x, axis=0)
    u, s, _ = np.linalg.svd(x / np.where(norm > 0, norm, 1), full_matrices=False)
    q = u[:, s > 1e-10 * s.max(initial=0)]
    return y - q @ (q.T @ y), candidates - q @ (q.T @ candidates)


def rank(spec: dict, rows: list[dict]) -> list[dict]:
    """Integral training screen. Measurements serve only to rank graph additions."""
    solver._rows(rows, "train")
    first = rows[0]
    targets = set(first["targets"])
    known = targets | set(first["inputs"]) | set(first["auxiliaries"])
    series = {
        k: np.concatenate(
            [(r["targets"] | r["inputs"] | r["auxiliaries"])[k] for r in rows]
        )
        for k in sorted(known)
    }
    dt = [np.diff(r["time"]) for r in rows]
    h = max(map(max, dt))
    tau = np.geomspace(h, max(2 * h, np.median(list(map(np.sum, dt)))), 9)
    idx = np.cumsum([0] + [len(v) + 1 for v in dt[:-1]])
    keep = np.setdiff1d(np.arange(len(next(iter(series.values())))), idx)
    hours = np.concatenate(dt)
    scale = np.concatenate(
        [np.full(len(d), 1 / np.sqrt(len(d) * len(rows))) for d in dt]
    )
    centers = {k: float(np.median(v[idx])) for k, v in series.items()}
    memory = {
        k: screen.exposures(v - centers[k], rows, tau)
        for k, v in series.items()
        if np.ptp(v) > 1e-10
    }
    results = []
    for y in sorted(targets):
        direct = parents(spec, y)
        used = occupied(spec, y, known)
        diff = spec["graph"]["variable_types"][y] == "differential"
        available = sorted(memory.keys() - used)
        if not available or np.std(series[y]) < 1e-10:
            continue

        def observe(mat, differential=diff):
            if differential:
                return scale[:, None] * hours[:, None] * (mat[keep] + mat[keep - 1]) / 2
            return scale[:, None] * mat[keep]

        previous = sorted((direct & known) - {y} | ({y} if diff else set()))
        existing = [np.ones_like(series[y]), *[series[n] for n in previous]]
        existing.extend(memory[n][:, 4] for n in sorted(used & memory.keys()))
        x = observe(np.column_stack(existing))
        response = series[y][keep]
        if diff:
            response = response - series[y][keep - 1]
        block = observe(np.column_stack([memory[n] for n in available]))
        residual, axes = partial(x, scale * response, block)
        for k, u in enumerate(available):
            section = slice(k * len(tau), (k + 1) * len(tau))
            samples = axes[:, section]
            power = np.sum(samples**2, axis=0)
            corr = samples.T @ residual
            meaningful = power > np.maximum(
                1e-20, 1e-12 * np.sum(block[:, section] ** 2, axis=0)
            )
            for sign in (-1, 1):
                scores = np.where(
                    meaningful,
                    np.maximum(sign * corr, 0) ** 2 / np.maximum(1e-20, power),
                    0,
                )
                i = int(np.argmax(scores))
                strength = float(scores[i] / np.var(series[y]))
                if not np.isfinite(strength) or strength < 1e-16:
                    continue
                # Bound the initial change to one output SD or one SD per memory time.
                radius = np.max(np.abs(memory[u][:, i]))
                limit = np.std(series[y]) / (
                    max(radius, 1e-12) * (tau[i] if diff else 1)
                )
                gain = float(sign * min(limit, abs(corr[i] / power[i])))
                results.append(
                    {
                        "link": [u, y, sign],
                        "score": strength,
                        "gain": gain,
                        "tau": float(tau[i]),
                        "center": centers[u],
                    }
                )
    return sorted(results, key=lambda s: (-s["score"], s["link"]))


def synthesize(spec: dict, offer: dict, names: set[str]) -> tuple[dict, str]:
    """Compile only trusted template syntax. No proposed string enters an equation."""
    u, y, sign = offer["link"]
    if (
        u not in names
        or y not in spec["graph"]["variable_types"]
        or type(sign) is not int
        or sign not in (-1, 1)
        or not np.isfinite([offer["gain"], offer["tau"], offer["center"]]).all()
        or sign * offer["gain"] <= 0
        or offer["tau"] <= 0
    ):
        raise ValueError("Unsafe initial graph proposal")
    edit = {"status": "revise", "driver": u, "target": y, "baseline": offer["center"]}
    child = input_contrast_revision.edit(spec, spec["formula"], edit, "filtered", names)
    rate, gain = child["revision"]["free"]
    (state,) = child["graph"]["sources"].keys() - spec["graph"]["sources"].keys()
    formula = child["formula"]
    if formula["equations"][y] != spec["formula"]["equations"][y] + f"+{gain}*{state}":
        raise ValueError("Unexpected additive port")
    op = "+" if sign == 1 else "-"
    formula["equations"][y] = (
        spec["formula"]["equations"][y] + f"{op}abs({gain})*{state}"
    )
    formula["parameters"].update(
        {rate: -float(np.log(offer["tau"])), gain: abs(offer["gain"])}
    )
    child["formula"] = solver.validate_formula(child["graph"], formula)
    return child, state


def prepare(text: str, rows: list[dict]) -> tuple[dict, dict]:
    _reader, contract = joint.prose_reader.incumbent(text, rows)
    screen = joint.integrated_specification.assess(contract, rows)
    if contract[
        "initialization_mode"
    ] != "shared_causal_initialization" or contract.get("balance"):
        raise ValueError("Need explicit first-order pathways and causal starts")
    request = joint.joint_construction.requests(contract, rows, screen)
    batch = pool.generate(request, rows, 2)
    if not batch["candidates"]:
        raise ValueError("No available initial graph")
    return request, batch


def build(text: str, rows: list[dict]) -> dict:
    """Return an unfitted graph bank, independent of all proposer identities."""
    request, batch = prepare(text, rows)
    core = batch["candidates"][0]
    contract = request["original"]
    constraints = pool.compile_cuts(contract, rows)
    names = set(rows[0]["inputs"] | rows[0]["auxiliaries"] | rows[0]["targets"])
    candidates = {}
    rejected = Counter()
    for offer in rank(core, rows):
        child, state = synthesize(core, offer, names)
        if not constraints.admissible(Graph.from_spec(child)):
            rejected["path_or_training_clause"] += 1
            continue
        issues = integrated_roster.forbidden_uses(contract, child)
        issues += common_construction.preflight(contract, child, rows)["reasons"]
        issues += revision_rehearsal.conflicts(request, child["graph"]["sources"])
        if issues:
            rejected["preflight"] += 1
            continue
        label = search.label(Link(*offer["link"]))
        candidates[label] = {"spec": child, "offer": offer, "state": state}
    return {
        "request": content_hash(request),
        "batch": batch,
        "candidates": candidates,
        "rejected": dict(rejected),
    }


def select(bank: dict, suggestions: set[Link]) -> dict:
    table = bank["candidates"]
    order = sorted(
        table, key=lambda k: (-table[k]["offer"]["score"], table[k]["offer"]["link"])
    )
    choices = [k for k in order if Link(*table[k]["offer"]["link"]) in suggestions]
    return {"key": (choices or order or [None])[0], "suggested": bool(choices)}


def compile_roster(bank: dict, key: str | None) -> dict:
    batch = bank["batch"]
    if key is None:
        return batch
    second = bank["candidates"][key]["spec"]
    meta = {
        "origin": "signed_memory",
        "spec_sha256": content_hash(second),
        "missing_effects": [],
    }
    return batch | {
        "candidates": [batch["candidates"][0], second],
        "provenance": [batch["provenance"][0], meta],
    }
