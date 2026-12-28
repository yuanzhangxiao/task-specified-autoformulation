"""Allocate a fixed count of pairs before the optimizer sees any candidate."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
from scipy.stats import qmc

from scripts.feedback_paths import fit, graph, integrate
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.process_evidence import coordinates

from . import decisions, library, priority


def continuation(t, trial: dict) -> list[dict]:
    """Revisit the same parent with standard and deterministic spread-out starts."""
    m = graph.restore(t.brief, trial["option"]["model"])
    field = integrate.Field.build(t.brief, m)
    previous = np.array(trial["result"]["theta"], dtype=float)
    if previous.shape != (field.count,) or not np.isfinite(previous).all():
        raise ValueError("Bad parent parameters")
    out = []
    count = priority.WIDTH * priority.WAVES
    spread = qmc.Halton(field.count, scramble=False)
    spread.fast_forward(1)
    draws = 2 * spread.random(2 * count) - 1
    for i in range(count):
        if i == 0:
            seeds = [previous.tolist(), None]
        elif i == 1:
            seeds = [
                None,
                (0.5 * previous + 0.5 * fit.initialize(field, t.data, 1)[0]).tolist(),
            ]
        else:
            seeds = []
            for j in range(2):
                origin, lo, hi = fit.initialize(field, t.data, j)
                if not j:
                    origin = previous
                v = draws[2 * i + j]
                proposed = origin * 4.0**v
                tiny = abs(origin) < 0.01
                proposed[tiny] = 0.1 * v[tiny]
                seeds.append(np.clip(proposed, lo, hi).tolist())
        out.append(
            {
                "family": "same",
                "source": "refit",
                "model": asdict(m),
                "key": m.key,
                "seeds": seeds,
                "cost": m.cost,
            }
        )
    return locks.plain(out)


def checked(t, x):
    if ("model" in x) == ("readout" in x):
        raise ValueError("One realization required")
    if "model" in x:
        m = graph.restore(t.brief, x["model"])
        f = integrate.Field.build(t.brief, m)
        if x["key"] != m.key or tuple(x["cost"]) != m.cost:
            raise ValueError("Unknown graph")
        for p in x["seeds"]:
            if p is not None and (
                np.shape(p) != (f.count,) or not np.isfinite(p).all()
            ):
                raise ValueError("Invalid aligned initialization")
    else:
        spec = coordinates.Link.restore(t.brief, x["readout"])
        if x["key"] != ids.content_hash(x["readout"]) or tuple(x["cost"]) != spec.cost:
            raise ValueError("Unknown observation")
        for p in x["seeds"]:
            spec.check(p)
    if len(x["seeds"]) != 2:
        raise ValueError("Expected a pair")


def slots(t, picks, offset: int, prior: list[dict]):
    """No retries. If necessary fill an unused pair from the common refit list."""
    width = priority.WIDTH
    if (
        offset not in (0, width)
        or len(picks) > width
        or len(prior) != width * priority.WAVES
    ):
        raise ValueError("Invalid allocation")
    out = {}
    for i in range(width):
        if i < len(picks):
            key, x = picks[i]
        else:
            key, x = "root", prior[offset + i] | {"source": "exhausted"}
        checked(t, x)
        for j, v in enumerate(x["seeds"]):
            name = f"new-{offset + i:02d}-{j}"
            option = {
                k: x[k]
                for k in ("key", "model", "readout", "source", "family", "cost")
                if k in x
            }
            out[name] = option | {"start": j, "initial": v, "parent": key}
    return locks.plain(out)


def plan_wave(
    t,
    ctx,
    arm: str,
    parent: dict,
    menu: dict,
    refits: list[dict],
    wave: dict | None = None,
):
    """An evidence update can continue a protected, competitive intermediate."""
    if arm not in priority.ARMS:
        raise ValueError("No such policy")
    width = priority.WIDTH
    prior = wave or {}
    offset = width if prior else 0
    used = {v["option"]["key"] for v in prior.values()} | {menu["basis"]}
    audit = {"branch": None, "history": [], "extra_screen": None}
    if arm == "refit":
        picks = [("root", x) for x in refits[offset : offset + width]]
    elif arm == "static":
        # Nominations are frozen jointly, before either wave is fitted.
        choices = priority.choose(menu, set(), priority.WAVES * width)
        picks = [("root", x) for x in choices[offset : offset + width]]
    else:
        picks = []
        child = priority.branch(parent, prior)
        history = priority.history(parent, prior)
        audit.update(branch=child, history=history)
        if child:
            record = prior[child]
            task = library.Task.make(t, ctx.program)
            sub = library.options(task, record)
            changed = priority.choose(
                sub, used, width // 2, evidence=record["assessment"], history=history
            )
            picks.extend((child, r) for r in changed)
            used.update(r["key"] for r in changed)
            audit["extra_screen"] = {
                "sha": ids.content_hash(sub),
                "counts": sub["counts"],
                "dropped": sub["dropped"],
                "size": len(sub["options"]),
            }
        optimistic = priority.choose(
            menu, used, width - len(picks), evidence=parent, history=history
        )
        picks.extend(("root", r) for r in optimistic)
    return {"slots": slots(t, picks, offset, refits), "audit": locks.plain(audit)}


def certified(parent: dict, ancestor: dict, assessment: dict) -> dict:
    """Require protection along every edit and relative to the original parent."""
    root = decisions.differences(parent["checks"], assessment["checks"])
    step = decisions.differences(ancestor["checks"], assessment["checks"])
    return {**root, "step": step, "protected": root["protected"] and step["protected"]}
