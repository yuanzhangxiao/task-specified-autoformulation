"""Bounded starts for the original homogeneous signed feedback graph."""

from __future__ import annotations

import numpy as np

from scripts.graph_release import locks
from scripts.orion_continuation import change
from scripts.orion_cycles import model as m
from scripts.orion_feedback.data import prepare, start_evidence
from scripts.orion_selection import phase

CAP = 360
SCREEN = 24
STARTS = ("polish", "local1", "local2", "slow-", "slow+", "fast-", "fast+")
ARMS = {"original": 0, "polish": 1, "local": 3, "expanded": len(STARTS)}
NEAR = 1.05
READ = [m.NAMES.index(k) for k in ("bias", "amplitude")]
POSITIVE = m.LOW > 0


def context(rows, parent):
    """Verify that units, preparation and matched decay belong to these rows."""
    change.verify(parent, "v4")
    src, target, scales, raw = prepare(rows)
    data, signs = phase._oriented(raw)
    evidence = start_evidence(data)
    if (
        src != parent["input"]
        or target != parent["target"]
        or signs != parent["orientation"]
        or scales != parent["scales"]
        or evidence != parent["structure"]["contrast"]
    ):
        raise ValueError("Training contract differs from the original fit")
    turns = parent["structure"]["constant_command_turns"]
    return data, (src, target, scales, signs, turns, evidence)


def linear(A, b):
    """Solve two weighted readout coordinates by an interior and four edge tests."""
    low, high = m.LOW[READ], m.HIGH[READ]
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    if np.all((low <= x) & (x <= high)):
        return x
    options = []
    for k in (0, 1):
        col = A[:, 1 - k]
        norm2 = col @ col
        for edge in (low[k], high[k]):
            q = low.copy()
            q[k] = edge
            if norm2 > 0:
                q[1 - k] = np.clip(
                    col @ (b - A[:, k] * edge) / norm2, low[1 - k], high[1 - k]
                )
            options.append(q)
    return min(options, key=lambda q: np.linalg.norm(A @ q - b))


def proposed(slot: str, incumbent, data, decay):
    """Distinct, fixed random streams depend on slot alone. No external parameters."""
    if slot not in STARTS[1:]:
        raise ValueError("Unknown restart pool")
    rng = np.random.default_rng(7321 + STARTS.index(slot))
    independent = slot[-1] in "+-"
    if independent:
        base = m.search.initial(
            slot.startswith("fast"), 1 if slot[-1] == "+" else -1, decay
        )
        width = 0.12
    else:
        base = np.asarray(incumbent)
        width = 0.025 if slot == "local1" else 0.08
    for i in range(SCREEN):
        z = rng.standard_normal(len(base)) * width
        q = base + z * (m.HIGH - m.LOW)
        q[POSITIVE] = base[POSITIVE] * np.exp(z[POSITIVE] * 5)
        q = np.clip(q, m.LOW, m.HIGH)
        if decay is not None:
            q[1] = decay
        if independent and i % 2:
            q = m.search.source_seed(data, q)
        yield q


def screen(sim, points):
    """Readout independence makes its local design exact for free simulation."""
    losses = []
    seeds = []
    for q in points:
        try:
            y, jac = sim.evaluate(q)
            A = sim.w[:, None] * jac[:, READ]
            b = sim.w * (sim.y - y) + A @ q[READ]
            q = q.copy()
            q[READ] = linear(A, b)
            loss = float(np.sum((A @ q[READ] - b) ** 2))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            loss = None
        losses.append(loss)
        seeds.append(q)
    idx = min(
        (i for i, v in enumerate(losses) if v is not None),
        key=losses.__getitem__,
        default=None,
    )
    return {
        "losses": losses,
        "index": idx,
        "start": None if idx is None else seeds[idx].tolist(),
    }


def certify(judge, info, slot, result):
    """Use the original training-only stress objective and qualification gates."""
    if result.get("rollout_loss") is None:
        return {"failure": result.get("failure", "Unresolved free simulation")}
    try:
        point = result["point"]
        rating = judge.assess(point)
        audit = judge.certify(point)
        trial = {
            "slot": slot,
            "path": "matched_restart",
            "limit": CAP,
            "selection": rating,
            **result,
        }
        payload = {
            "routes": {"stable": slot},
            "history": [trial],
            "audits": {slot: audit},
            "evaluations": result["evaluations"],
        }
        export = m._export(payload, "stable", *info)
        change.verify(export, "v4")
        return {"model": export}
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return {"failure": str(exc)}


def trial(rows, parent, slot, informed=None):
    """Keep the full-informed diagnostic explicitly outside every clean slot."""
    if (slot == "informed") != (informed is not None) or slot not in (
        *STARTS,
        "informed",
    ):
        raise ValueError("Incompatible source and slot")
    data, info = context(rows, parent)
    judge = m.search.Judge(data)
    decay = info[-1]["decay"]
    free = [i for i in range(len(m.NAMES)) if i != 1 or decay is None]
    incumbent = [parent["parameters"][k] for k in m.NAMES]
    if slot == "informed":
        plan = change.seed("v4", informed, info[2], info[3], decay)
    elif slot == "polish":
        if (
            judge.assess(incumbent) != parent["optimizer"]["selection"]
            or judge.certify(incumbent) != parent["audit"]
        ):
            raise ValueError("Original training replay changed")
        plan = {"start": incumbent}
    else:
        plan = screen(judge.sim, proposed(slot, incumbent, data, decay))
    record = {"slot": slot, "screening": plan}
    if plan["start"] is None:
        return record | {"failure": "No resolved proposals"}
    if slot == "informed":
        record["initial"] = certify(
            judge,
            info,
            "projected",
            {
                "point": plan["start"],
                "strength": 0.0,
                "horizon": 1.0,
                "source_weight": 0.0,
                "evaluations": 0,
                "fitted": [],
                "converged": False,
                "rollout_loss": judge.sim.loss(plan["start"]),
            },
        )
    opt = m.search.refine(judge.sim, plan["start"], free, CAP)
    return locks.plain(record | {"optimizer": opt} | certify(judge, info, slot, opt))


def decisions(parent, trials):
    """Keep the original in each arm. A diagnostic is never an eligible trial."""
    if set(trials) != set(STARTS) or any(v["slot"] != k for k, v in trials.items()):
        raise ValueError("Incomplete or contaminated clean restart panel")
    pool = {"original": parent}
    pool.update({k: trials[k]["model"] for k in STARTS if "model" in trials[k]})

    def loss(k):
        return pool[k]["training_nmse"]

    def risk(k):
        return pool[k]["optimizer"]["selection"]["risk"]

    choices = {}
    for arm, n in ARMS.items():
        valid = [
            k
            for k in ("original", *STARTS[:n])
            if k in pool and loss(k) <= loss("original")
        ]
        choices[arm] = min(valid, key=risk)
    choices["loss"] = min(pool, key=loss)
    near = [k for k in pool if loss(k) <= NEAR * loss(choices["loss"])]
    return {"choices": choices, "near": near}, pool
