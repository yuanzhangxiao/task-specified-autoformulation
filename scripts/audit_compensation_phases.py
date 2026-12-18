"""Test additional per-output phase protections on locked training revisions."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import feedback_limits, feedback_windows
from autoformalism.staged_topology import content_hash
from scripts import run_compensation_rehearsal as study

POLICY = {
    "protocol": "paired-phase-audit-1",
    "training_only": True,
    "starts": 2,
    "budget": 500,
    "arms": ["all_phases", "all_levels"],
    "export": False,
}


def _solve(engine, limits, curves, reference, trial, keys, pick, pair, levels, start):
    """Fit the same coordinates with tighter constraints on the whole waveform."""
    params = reference["fit"]["parameters"]
    initial = {k: params.get(k, 0.0) for k in keys}
    if any(k not in params and k not in keys for k in engine.keys):
        raise ValueError("Unbound coordinate")
    indices = [
        next(i for i, r in enumerate(engine.rows) if r.trajectory_id == pair[k])
        for k in ("on", "off")
    ]
    records = [engine.records[i] for i in indices]
    exposed, control = (limits.events[pair[k]] for k in ("on", "off"))
    errors = limits.errors(curves)
    # The existing primary peak guard uses the measured height. Orion uses
    # training SD for all channels. Impose both tolerances in their own units.
    primary = engine.names.index(pair["target"])
    delta = (engine.obs[primary, exposed] - engine.obs[primary, control])[
        pair["start"] :
    ]
    index = pair["start"] + int(np.argmax(abs(delta)))
    height = max(abs(delta)) / engine.scale[primary]

    def peak_error():
        return (
            errors[primary, exposed, 0][index] - errors[primary, control, 0][index]
        ) / height

    peak_allowance = np.hypot(peak_error(), np.sqrt(study.paths.EPS / 2))
    units = np.array([max(abs(initial[k]), abs(trial[k]), 0.1) for k in keys])
    x0 = np.array([(trial if start else initial)[k] for k in keys]) / units
    route = pick["route"]
    bounds = []
    for k, scale in zip(keys, units, strict=True):
        if k == route["upstream_gain"]:
            bounds.append(tuple(sorted((0.0, initial[k] / scale))))
        elif k == route.get("log_rate"):
            span = np.median([r.time[-1] - r.time[0] for r in engine.rows])
            step = max(max(np.diff(r.time)) for r in engine.rows)
            bounds.append((-np.log(span) / scale, -np.log(step) / scale))
        else:
            bounds.append((None, None))

    def point(x):
        return params | dict(zip(keys, (x * units).tolist(), strict=True))

    def score():
        diff = (errors[:, exposed] - errors[:, control])[:, pair["start"] :, 0]
        return float(np.mean(diff**2))

    base = max(score(), study.paths.EPS)
    fixed = [
        k
        for k in limits.base
        if not k.startswith("level/")
        or (levels and k.startswith("level/" + pair["on"] + "/"))
    ]
    cache = {}

    def value(x):
        if tuple(x) not in cache:
            if len(cache) >= POLICY["budget"]:
                raise TimeoutError
            for (pred, _), region in zip(
                engine.model.run(records, engine.vector(point(x))),
                (exposed, control),
                strict=True,
            ):
                errors[:, region, 0] = (pred - engine.obs[:, region]) / engine.scale[
                    :, None
                ]
            losses = limits.losses(errors)
            available = [
                (limits.base[k] + study.paths.EPS / 2 - losses[k][0])
                / max(1e-6, limits.base[k])
                for k in fixed
            ]
            ratio = peak_error() / peak_allowance
            available.extend([1 - ratio, 1 + ratio])
            cache[tuple(x)] = score() / base, np.array(available)
        return cache[tuple(x)]

    out = {"initial": point(x0), "keys": keys}
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = minimize(
                lambda x: value(x)[0],
                x0,
                bounds=bounds,
                method="SLSQP",
                constraints={"type": "ineq", "fun": lambda x: value(x)[1]},
                options={"maxiter": 100, "ftol": 1e-10},
            )
            ok = bool(result.success and np.all(value(result.x)[1] >= -1e-8))
    except (TimeoutError, ArithmeticError) as exc:
        return out | {
            "success": False,
            "reason": type(exc).__name__,
            "calls": len(cache),
        }
    return out | {
        "success": ok,
        "parameters": point(result.x) if ok else None,
        "reason": str(result.message),
        "calls": len(cache),
    }


def _recheck(engine, limits, curves, refs, evidence, shot, levels, start):
    row = study.verify._inspect(
        engine, refs, evidence, {r["trajectory_id"]: r for r in curves}, shot, start
    )
    if "report" in row:
        replay = engine.replay({"parameters": shot["parameters"]})[1]
        audit = limits.compare(replay["curves"])
        row["windows"] = audit
        row["violations"] += [
            k for k in audit["violations"] if levels or not k.startswith("level/")
        ] + row["collateral"]
    return row


def _one(root, pin, task, joint, choice, old):
    spec = choice["model"]["spec"]
    c = old["model"]["contract"]
    fitted = old["model"]["fit"]
    _, train, _ = study.study.engine._input(task, choice["omitted"])
    steps = fitted.get("rk4_substeps", 2)
    parent = study.protected._engine(c, old["model"]["spec"], train, 100, steps)
    refs = study._references(joint, old, parent)
    curves = parent.replay(dict(fitted))[1]["curves"]
    evidence = choice["evidence"]
    pick = evidence["nomination"]
    pair = evidence["diagnostics"][pick["index"]]["pair"]
    windows = feedback_windows.assess(refs[0], curves, parent.scales, train=train)
    if windows["status"] != "selected":
        return {"status": "no selected contrast"}
    limits = feedback_limits.Limits(parent, windows, curves)
    e = study.protected._engine(c, spec, train, 100, steps)
    selected = choice["audit"]["arms"][choice["audit"]["selected"]]
    best = selected["attempts"][selected["best"]]["shot"]
    trial = choice["model"]["fit"]["parameters"]
    if trial != best["parameters"] or e.names != parent.names:
        raise ValueError("Wrong revised model")
    result = {
        "status": "diagnostic",
        "baseline": limits.compare(curves),
        "earlier_revision": limits.compare(
            e.replay({"parameters": trial})[1]["curves"]
        ),
        "selection": windows["selection"],
        "arms": {},
    }
    for arm in POLICY["arms"]:
        rows = []
        levels = arm == "all_levels"
        for start in range(2):
            tag = f"{arm}-{start}"
            shot = study.protected.release.checkpoint(
                root,
                tag,
                pin,
                partial(
                    _solve,
                    e,
                    limits,
                    curves,
                    refs[0],
                    trial,
                    best["keys"],
                    pick,
                    pair,
                    levels,
                    start,
                ),
            )
            row = study.protected.release.checkpoint(
                root,
                tag + "-check",
                content_hash([pin, shot]),
                partial(
                    _recheck, e, limits, curves, refs, evidence, shot, levels, start
                ),
            )
            rows.append(row)
        agreed = study.verify._agreement(rows)
        summary = {
            "agreement": agreed,
            "calls": sum(x["shot"]["calls"] for x in rows),
            "attempts": [
                {k: v for k, v in r.items() if k not in ("report", "interval")}
                for r in rows
            ],
        }
        if agreed:
            proof = study.verify.fit._diagnose(c, spec, train)
            receipt, _ = study.verify._accept(e, rows, proof, pin)
            summary["admission"] = receipt
        result["arms"][arm] = summary
    return result


def run(root: Path, panel: Path, source: Path, joint: Path):
    """Never consume the previous assessment or any omitted observations."""
    for folder in (panel, source, joint):
        if root.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Keep locked inputs unchanged")
    locked, _, choices = study._verified(source, joint)
    plan = sealed_read(panel / "plan.json")
    fixed = sealed_read(panel / "locked.json")
    if (
        fixed["choices"].keys() != choices.keys()
        or fixed["plan"] != plan["artifact_sha256"]
        or plan["source"] != locked["artifact_sha256"]
        or not plan["policy"]["training_only"]
    ):
        raise ValueError("Changed panel")
    with _lock(root):
        binding = sealed_write(
            root / "plan.json",
            {
                "lock": fixed["artifact_sha256"],
                "policy": POLICY,
                "code": study._plan(locked),
                "script": content_hash(Path(__file__).read_text()),
            },
        )
        results = {}
        for label, old in choices.items():
            choice = sealed_read(panel / label / "choice.json")
            if (
                choice["artifact_sha256"] != fixed["choices"][label]
                or choice["original"] != old["artifact_sha256"]
                or choice["omitted"] != old["omitted"]
                or choice["plan"] != fixed["plan"]
            ):
                raise ValueError("Unbound edit")
            if choice["status"] != "revised":
                continue
            key = content_hash([binding, choice["artifact_sha256"]])
            results[label] = study.protected.release.checkpoint(
                root / label,
                "audit",
                key,
                partial(
                    _one,
                    root / label,
                    key,
                    label.split("/")[0],
                    joint / label,
                    choice,
                    old,
                ),
            )
        return sealed_write(
            root / "summary.json",
            {
                "plan": binding["artifact_sha256"],
                "diagnostic_only": True,
                "results": results,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "panel", "source", "joint"):
        cli.add_argument("--" + key, type=Path, required=True)
    print(run(**vars(cli.parse_args()))["artifact_sha256"])
