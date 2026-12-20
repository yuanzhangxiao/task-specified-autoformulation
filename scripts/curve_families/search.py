"""Enumerate families, bind their arguments and score by local fit improvement."""

from __future__ import annotations

import ast
from copy import deepcopy

import numpy as np

from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.fit_recovery_search import _tangent

from . import grammar, tangent

ROUNDS = 3
SEED = ("X", "X*Y")
CURVES = ("sin(X)", "tanh(X)", "exp(-X**2)")
CONTROL = ("refit", "small", "wide", "progressive", "three_shapes")
GENERATED = ("proposed", "combined")


def families(
    policy: str, round_id: int, extra: tuple[str, ...] = ()
) -> tuple[str, ...]:
    """Progress by one polynomial order and gate level per round."""
    if policy not in (*CONTROL, *GENERATED) or not 0 <= round_id < ROUNDS:
        raise ValueError("Unregistered arm or round")
    if policy == "refit":
        return ()
    menu = list(SEED)
    if policy == "three_shapes":
        menu.extend(CURVES)
    if policy in ("wide", "progressive", "combined"):
        depth = round_id if policy == "progressive" else ROUNDS - 1
        for degree in range(1, depth + 1):
            prefix = "Y*" * (degree - 1)
            menu.extend([prefix + "X**2*Y", *(prefix + f for f in CURVES)])
    if policy in GENERATED:
        if len(extra) > len(grammar.SLOTS):
            raise ValueError("Too many new families")
        menu.extend(extra)
    return tuple(dict.fromkeys(menu))


def menu(slots: dict, shapes: tuple[str, ...]) -> dict:
    """Generate candidates, including binding both slots to the same variable."""
    pool = {}
    for shape in shapes:
        node = grammar.compile_shape(shape)
        pair = any(isinstance(u, ast.Name) and u.id == "Y" for u in ast.walk(node))
        for b in grammar.SCALES:
            # Scaling a homogeneous monomial only changes the fitted coefficient.
            if b != 1 and shape in ("X", "X*Y", "X**2*Y", "Y*X**2*Y"):
                continue
            for name, x in slots.items():
                for other in slots if pair else [""]:
                    try:
                        expr = grammar.bind(
                            node, b, x["text"], slots[other]["text"] if pair else ""
                        )
                    except ValueError:
                        continue
                    pool.setdefault(
                        expr,
                        {
                            "family": shape,
                            "arguments": [name, other] if pair else [name],
                            "scale": b,
                        },
                    )
    return pool


def append(spec: dict, y: str, expr: str) -> tuple[dict, str]:
    """A nested field edit. Revalidate the exact same graph and initializers."""
    child = deepcopy(spec)
    f = child["formula"]
    used = set(f["parameters"]) | set(child["graph"]["variable_types"])
    used.update(v for src in child["graph"]["sources"].values() for v in src)
    name = next(
        f"extraGain{i}" for i in range(len(used) + 1) if f"extraGain{i}" not in used
    )
    f["parameters"][name] = 0.0
    f["equations"][y] = f"({f['equations'][y]})+{name}*({expr})"
    child["formula"] = solver.validate_formula(child["graph"], f)
    return child, name


def rank(e, pool: dict, excluded: set[str]) -> dict:
    """Project out the refit directions. An apparent gain still needs a full fit."""
    (y,) = e.names
    stages = tangent.stages(e, sorted(e.graph["sources"][y]))
    coeff = tangent.gains(e)
    free = [k for k, on in zip(e.keys, e.free, strict=True) if on]
    columns = _tangent(e)(e.start)[0][:, [free.index(k) for k in coeff]]
    predicted = np.concatenate([a[0] for a, _ in e.model.run(e.records, e.start)])
    weights = np.concatenate(
        [
            np.r_[
                0.0,
                np.full(
                    len(r.time) - 1,
                    1 / (e.scale[0] * np.sqrt(len(e.rows) * (len(r.time) - 1))),
                ),
            ]
            for r in e.rows
        ]
    )
    existing = (weights[:, None] * columns)[weights > 0]
    residual = (weights * (e.obs[0] - predicted))[weights > 0]
    offered = sorted(pool.keys() - excluded)
    changes = []
    for i in range(0, len(offered), 32):
        batch = offered[i : i + 32]
        raw = stages.columns(batch)
        scores = tangent.project(residual, existing, raw * weights[weights > 0, None])
        changes.extend((float(v), k) for v, k in zip(scores, batch, strict=True))
    top = sorted(changes, key=lambda p: (-p[0], len(p[1]), p[1]))
    rejected = 0
    picked = None
    for v, k in top:
        if v <= max(1e-16, float(residual @ residual) * 1e-10):
            break
        try:
            _, name = append(e.spec, y, k)
        except ValueError:
            # AST budget or an exactly canceled expression.
            rejected += 1
            continue
        picked = {**pool[k], "gain": name, "expression": k, "local_reduction": v}
        break
    return {
        "current_loss": float(residual @ residual),
        "screened": len(top),
        "rejected_bindings": rejected,
        "gains": coeff,
        "chosen": picked,
        "top": [{**pool[k], "local_reduction": v} for v, k in top[:5]],
    }
