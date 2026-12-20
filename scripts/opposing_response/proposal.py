"""Check and compare two signed closed feedback loops on fitting data only."""

from __future__ import annotations

import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.orion_cycles import model as old
from scripts.orion_feedback.data import Event
from scripts.response_windows.loss import Aligned, build

from . import field, fit


def _squared(values):
    return float(np.mean([np.mean(v**2) for v in values]))


def assess(data, point):
    """Mirror the predecessor's schedule stress and pathway checks."""
    prepared = [field.checked(e, point) for e in data]
    high = [p[0][:, -1] for p in prepared]

    def run(inputs, params=point, cut=""):
        return [field.replay(e, params, 2, cut)[:, -1] for e in inputs]

    y = run(data)
    coarse_gap = max(float(np.max(abs(a - b))) for a, b in zip(high, y, strict=True))
    if coarse_gap > 1e-3:
        raise ValueError("Fitting-grid check failed")

    def change(x):
        return _squared([a - b for a, b in zip(y, x, strict=True)])

    def adjust(i, v):
        q = point.copy()
        q[i] *= v
        return change(run(data, q))

    probes = {
        "memory_to_loop": change(run(data, cut="memory")),
        "opposing_coupling": change(run(data, cut="inhibition")),
        "memory": adjust(0, 0),
        "excitation": adjust(19, 0.95),
        "self_feedback": adjust(4, 0.95),
        "generation": adjust(13, 0.95),
        "input": change(run([Event(e.t, np.zeros_like(e.u), e.y) for e in data])),
    }
    if min(probes.values()) <= 1.0e-10:
        raise ValueError("Unresolved training pathway")
    delta = np.mean(
        [
            change(run([Event(e.t, amp * e.u, e.y) for e in data]))
            for amp in (0.975, 1.025)
        ]
    )
    t = np.linspace(
        0.0,
        np.median([e.t[-1] for e in data]),
        int(np.median([len(e.t) for e in data])),
    )
    y0 = np.full_like(t, np.median([e.y[0] for e in data]))
    plateau = np.concatenate(
        run([Event(t, np.full_like(t, sign), y0) for sign in (-1.0, 1.0)])
    )
    lo = min(np.min(e.y) for e in data) - 0.5
    hi = max(np.max(e.y) for e in data) + 0.5
    excess = np.mean((plateau - np.clip(plateau, lo, hi)) ** 2)
    level = _squared([a - e.y[1:] for a, e in zip(high, data, strict=True)])
    train = _squared([a - e.y[1:] for a, e in zip(y, data, strict=True)])
    return {
        "level": level,
        "risk": float(train + delta + excess),
        "sensitivity": float(delta),
        "plateau_penalty": float(excess),
        "grid_gap": coarse_gap,
        "mesh_gap": max(a[1] for a in prepared),
        "rms_changes": {k: v**0.5 for k, v in probes.items()},
    }, np.concatenate(high)


def _trial(key, report, parent, solution, steps):
    p = solution["point"]
    model = {k: parent[k] for k in ["input", "target", "orientation", "scales"]}
    model.update(
        protocol=field.VERSION,
        route=key,
        equations=field.equations(),
        parameters=dict(zip(field.NAMES, p, strict=True)),
        training_nmse=report["level"],
        audit=report,
        active_parameters=len(p) if key == "innovation" else len(p) - len(field.QUICK),
        stages=steps,
        converged=solution["converged"],
        parent=parent["artifact_sha256"],
    )
    return model | {"artifact_sha256": content_hash(model)}


def select(trials):
    """Protect signs of observed paired responses in addition to fit and stress."""
    parent = trials["parent"]["report"]
    candidates = ["parent"]
    for key in sorted(set(trials) - {"parent"}):
        info = trials[key]["report"]
        if info["level"] < parent["level"] and not any(
            a and not b for a, b in zip(parent["aligned"], info["aligned"], strict=True)
        ):
            candidates.append(key)
    return min(candidates, key=lambda k: trials[k]["report"]["risk"])


def compare(rows, parent, stage):
    src, target, scales, raw = old.prepare(rows)
    data, signs = old.phase._oriented(raw)
    if (src, target, scales, signs) != tuple(
        parent[k] for k in ("input", "target", "scales", "orientation")
    ) or parent["artifact_sha256"] != content_hash(
        {k: v for k, v in parent.items() if k != "artifact_sha256"}
    ):
        raise ValueError("Mismatched predecessor")
    point = np.array([parent["parameters"][k] for k in old.NAMES])
    pairs = build([Aligned(e.t, e.u, e.y) for e in data])
    locked = old.start_evidence(data)["decay"] is not None
    initial = np.concatenate([old.checked(e, point)[0][1:] for e in data])
    truth = np.concatenate([e.y[1:] for e in data])
    split = np.cumsum([len(e.t) - 1 for e in data[:-1]])
    before = _squared(np.split(initial - truth, split))
    if abs(parent["training_nmse"] - before) > 1e-8:
        raise ValueError("Training error mismatch")
    base = {
        "level": before,
        "risk": old.search.Judge(data).assess(point)["risk"],
        "aligned": pairs.describe(initial)["aligned"],
    }
    trials = {"parent": {"model": parent, "report": base}}
    choices = {"parent": "parent"}
    failures = {}
    sims = {}
    work = {}
    for name in ("stored", "innovation"):
        fast = name == "innovation"
        choices[name] = "parent"
        work[name] = []
        try:
            trial = stage(
                name + "-projection", lambda use=fast: fit.seed(data, point, use)
            )
            for index, (mix, budget) in enumerate((*fit.PATH, (1.0, 100))):
                factor = 1 if index < len(fit.PATH) else 2
                if factor not in sims:
                    sims[factor] = fit.Continuation(data, point, factor)

                def run(
                    sim=sims[factor], v=trial["point"], actual=fast, m=mix, cap=budget
                ):
                    return fit.refine(sim, v, actual, m, cap, locked=locked)

                trial = stage(name + "-" + str(index), run)
                work[name].append({k: v for k, v in trial.items() if k != "point"})
            report, y = assess(data, np.array(trial["point"]))
            report["aligned"] = pairs.describe(y)["aligned"]
            trials[name] = {
                "report": report,
                "model": _trial(name, report, parent, trial, work[name]),
            }
            choices[name] = name
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            failures[name] = str(exc)
    choices["selected"] = select(trials)
    choices["loss_only"] = min(trials, key=lambda k: trials[k]["report"]["level"])
    return {
        "choices": choices,
        "trials": trials,
        "work": work,
        "failures": failures,
        "decay_pinned": locked,
    }
