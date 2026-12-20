"""A signed feedback constructor for common preparation and an observed output."""

from __future__ import annotations

from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import reference
from scripts.graph_release import locks

from .data import Event, event, normalize, prepare, start_evidence
from .dynamics import HIGH, LOW, NAMES, paired_replay
from .optimize import Rollout, refine, seed

PROTOCOL = "shared-feedback-1"
STARTS = ((4.0, 0.25), (4.0, 1.0), (4.0, 4.0), (8.0, 0.25), (8.0, 1.0), (8.0, 4.0))
SEARCH = 105
FINISH = 235
FAMILIES = {"additive": 14, "modulated": 19}


def implementation() -> dict:
    return {
        p.name: content_hash(p.read_text())
        for p in [*sorted(Path(__file__).parent.glob("*.py")), Path(reference.__file__)]
    }


def _seal(d: dict) -> dict:
    return locks.plain({**d, "artifact_sha256": content_hash(d)})


def _equations(simple: bool) -> dict:
    return {
        "units": "s = (time - start_time) / scales.time. Derivatives are per s.",
        "u": "(supplied_input - input_origin) / input_scale, piecewise linear",
        "dm/ds": "memory_rate * (u - m)",
        "da/ds": (
            "bias + linear*a + quadratic*a^2 - damping*a^3 - r + drive*m"
            + ("" if simple else " + curvature*m^2 + modulation*m*a + innovation*(u-m)")
        ),
        "dr/ds": "recovery_gain*a - recovery_rate*r + recovery_drive*m",
        "dy/ds": (
            "offset + amplitude*tanh("
            + ("a" if simple else "a + recovery_read*r + memory_read*m")
            + ") - output_rate*y"
        ),
        "initial": {
            "m": "0",
            "a": "activation0",
            "r": "recovery0",
            "y": "(measured_start - output_origin) / output_scale",
        },
        "observation": "output_origin + output_scale*y",
        "scaling": "input_scale = scales.input, output_scale = scales.output",
    }


def _audit(p: np.ndarray, sim: Rollout, events: list[Event]) -> dict:
    """Keep only active mechanisms and reproducible full rollouts."""
    curve, _ = sim.evaluate(p)
    probes = {}
    for name, indices, scale in [
        ("input_excluded", [8, 11, 14, 15, 16, 18], 0.0),
        ("memory_frozen", [0], 0.0),
        ("opposing_coupling_at_95_percent", [6], 0.95),
        ("cubic_damping_at_95_percent", [5], 0.95),
    ]:
        alt = p.copy()
        alt[indices] *= scale
        changed, _ = sim.evaluate(alt)
        probes[name] = float(np.linalg.norm((changed - curve) * sim.weight))
    # Cut every path from m into the dynamic loop. Preserve both any
    # instantaneous innovation*u and the separate memory-to-output path.
    cut = p.copy()
    cut[8] = cut[16]
    cut[[11, 14, 15]] = 0.0
    disconnected, _ = sim.evaluate(cut)
    effect = curve - disconnected
    probes["memory_to_loop"] = float(np.linalg.norm(effect * sim.weight))
    for index, key in [(5, "damping"), (6, "recovery")]:
        weak = p.copy()
        cut_weak = cut.copy()
        weak[index] *= 0.95
        cut_weak[index] *= 0.95
        response = sim.evaluate(weak)[0] - sim.evaluate(cut_weak)[0]
        probes["memory_by_" + key] = float(
            np.linalg.norm((effect - response) * sim.weight)
        )
    if min(probes.values()) <= 1e-5:
        raise ValueError("No resolved effect for a required pathway")
    fine = []
    gaps = []
    for e in events:
        x, gap = paired_replay(e, p.tolist())
        fine.append(x[1:])
        gaps.append(gap)
    response = np.concatenate(fine)
    diff = float(np.max(abs(response - curve)))
    if diff > 1e-3:
        raise ValueError("Optimization and independent rollout disagree")
    return {
        "training_nmse": float(np.sum(((response - sim.y) * sim.weight) ** 2)),
        "fine_grid_max_gap": max(gaps),
        "training_grid_max_gap": diff,
        "probe_rms_output_sd": probes,
        "scope": "Training-path sensitivity only. No unique latent interpretation.",
    }


def _slot(sim, p, free, budget):
    point, info = refine(sim, p, free, budget)
    return {"point": point.tolist(), "optimizer": info}


def _model(family, source, target, s, evidence, free, p, audit, history, chosen):
    free_idx = FAMILIES[family]
    info = history[chosen]["optimizer"]
    return _seal(
        {
            "protocol": PROTOCOL,
            "family": family,
            "input": source,
            "target": target,
            "parameters": dict(
                zip(NAMES[:free_idx], p[:free_idx].tolist(), strict=True)
            ),
            "scales": s,
            "equations": _equations(family == "additive"),
            "complexity": {
                "states": 4,
                "latent": 3,
                "estimated": free_idx,
                "joint_fit": len(free),
                "fixed_by_start_contrast": free_idx - len(free),
            },
            "structure": {
                "m": "Leaky, signed latent command memory.",
                "a": "Latent signed activation with cubic self-limitation.",
                "r": "Latent recovery driven by activation. It opposes activation.",
                "y": "Measured output (SD units) with saturating drive.",
                "initialization": "Shared latent preparation. Measured y start.",
                "roles": "One external command to one signed target.",
                "input_encoding": "Linear interpolation without state resets.",
                "contrast": evidence,
            },
            "constraints": {
                "state_domain": "signed",
                "bounds": {
                    n: [float(lo), float(hi)]
                    for n, lo, hi in zip(NAMES, LOW, HIGH, strict=True)
                    if n in NAMES[:free_idx]
                },
                "stability": "Cubic damping and positive rates bound states for "
                "bounded commands. Oscillations are permitted.",
            },
            "training_nmse": audit["training_nmse"],
            "audit": audit,
            "converged": info["converged"],
            "optimizer": info,
            "work": {
                "evaluations": sum(x["optimizer"]["evaluations"] for x in history),
                "chosen": chosen,
                "history": [
                    {k: v for k, v in x.items() if k != "point"} for x in history
                ],
            },
        }
    )


def _family(family, sim, finer, data, evidence, info, stage):
    free = [i for i in range(FAMILIES[family]) if i != 1 or evidence["decay"] is None]
    history = []

    def trial(name, point, limit):
        engine = finer if name == "polish" else sim
        value = stage(family + "-" + name, partial(_slot, engine, point, free, limit))
        history.append({"slot": name, **value})

    for i, (km, nu) in enumerate(STARTS):
        point = seed(data, evidence["decay"] or 0.5, nu)
        point[0] = km
        trial(str(i), point, SEARCH)

    def ranked():
        return sorted(
            [i for i, x in enumerate(history) if x["optimizer"]["loss"] is not None],
            key=lambda i: history[i]["optimizer"]["loss"],
        )

    if not ranked():
        return {
            "failure": "No finite initial fit",
            "work": {
                "evaluations": sum(x["optimizer"]["evaluations"] for x in history)
            },
        }
    best = history[ranked()[0]]
    trial("polish", np.array(best["point"]), FINISH)
    failures = []
    # Never choose between proposals based on losses from different grids.
    rescored = []
    for i in ranked():
        try:
            output, _ = finer.evaluate(np.array(history[i]["point"]))
        except ValueError as exc:
            failures.append({"slot": i, "error": str(exc)})
            continue
        cost = float(np.sum(((output - finer.y) * finer.weight) ** 2))
        history[i]["refined_grid_nmse"] = cost
        rescored.append((cost, i))
    for _, i in sorted(rescored):
        point = np.array(history[i]["point"])
        try:
            audit = _audit(point, finer, data)
        except ValueError as exc:
            failures.append({"slot": i, "error": str(exc)})
            continue
        audit["earlier_rejections"] = failures
        return _model(family, *info, evidence, free, point, audit, history, i)
    return {
        "failure": "No qualified rollout",
        "rejections": failures,
        "work": {"evaluations": sum(x["optimizer"]["evaluations"] for x in history)},
    }


def comparison(rows: list[dict], *, checkpoint: Path | None = None) -> dict:
    """Fit both families on this subset only. Prefer the simpler near-tie."""
    source, target, s, data = prepare(rows)
    evidence = start_evidence(data)
    pin = implementation()
    with _lock(checkpoint) if checkpoint is not None else nullcontext():
        if checkpoint is not None:
            identity = locks.pin(checkpoint, {"training": content_hash(rows)}, pin)

        def stage(name, fn):
            if checkpoint is None:
                return fn()
            return locks.stage(checkpoint, name, identity, fn)

        sim = Rollout(data)
        finer = Rollout(data, 2)
        models = {
            k: _family(k, sim, finer, data, evidence, (source, target, s), stage)
            for k in FAMILIES
        }
        eligible = {
            k: v["training_nmse"] for k, v in models.items() if "failure" not in v
        }
        if not eligible:
            raise ValueError("No qualified feedback structure on this training subset")
        chosen = next(
            k for k, v in eligible.items() if v <= 1.05 * min(eligible.values()) + 1e-12
        )
        total = sum(v["work"]["evaluations"] for v in models.values() if "work" in v)
        for m in models.values():
            if "work" in m:
                m["work"]["campaign_evaluations"] = total
                m.pop("artifact_sha256", None)
                m["artifact_sha256"] = content_hash(m)
        if pin != implementation():
            raise ValueError("Changed implementation during fitting")
        return _seal(
            {
                "protocol": PROTOCOL,
                "models": models,
                "chosen": chosen,
                "rule": "Fewest parameters within 5% of best training NMSE",
                "training_only": True,
            }
        )


def fit(rows: list[dict], *, checkpoint: Path | None = None) -> dict:
    """Input-only contract routing is the caller's responsibility."""
    experiment = comparison(rows, checkpoint=checkpoint)
    return experiment["models"][experiment["chosen"]]


def predict(model: dict, request: dict) -> dict[str, list[float]]:
    """One prospective replay with literal measured start and two finer grids."""
    if (
        not isinstance(model, dict)
        or model.get("protocol") != PROTOCOL
        or model.get("artifact_sha256")
        != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"})
    ):
        raise ValueError("Invalid feedback model seal")
    source, target = model["input"], model["target"]
    e = event(request, source, target, training=False)
    params = model["parameters"]
    n = FAMILIES[model["family"]]
    if set(params) != set(NAMES[:n]):
        raise ValueError("Inconsistent parameter inventory")
    p = [params.get(k, 0.0) for k in NAMES]
    if not np.all((p >= LOW) & (p <= HIGH)):
        raise ValueError("Coefficient outside permitted bounds")
    s = model["scales"]
    y, _ = paired_replay(normalize(s, e), p)
    values = s["output_origin"] + s["output"] * y
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite reconstructed output")
    return {target: [float(e.y[0]), *values[1:].tolist()]}
