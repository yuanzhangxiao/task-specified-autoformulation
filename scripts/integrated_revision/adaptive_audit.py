"""Numerical cross-check of funded interventions, strictly downstream of fitting.

Read only the public training inputs, authenticated choice and accounting. The
comparison integrates physical latent levels with independent scalar functions
and adaptive DOP853 steps. There is no code path to search or service.
"""

from __future__ import annotations

import argparse
from collections import Counter
from math import isclose
from pathlib import Path

import numpy as np

from autoformalism.research.integrated_forecast import inputs
from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.joint_construction import reintegrate
from scripts.model_discovery.inputs import load
from scripts.robust_transfer import backup
from scripts.robust_transfer.surgery import Seed
from scripts.scratch_transfer import registry

from . import local, resolution, upstream


def inspect(t, point):
    if point is None or "model" not in point:
        return {"status": "no_ode"}
    if point.get("addition"):
        return {"status": "outside_scalar_grammar"}
    result = point["result"]
    factor = result.get("factor", 1)
    baseline = resolution.values(t, Seed.parent(point), factor)
    if result["issues"] or not isclose(
        t.loss(baseline)["loss"], result["loss"], rel_tol=2e-11, abs_tol=5e-12
    ):
        raise ValueError("Changed RK replay on the original grid")
    record = {"option": {"model": point["model"]}, "result": {"theta": result["theta"]}}
    try:
        curves = [
            reintegrate.predict(t.brief.keys, t.data.info, record, inputs(row))
            for row in t.rows
        ]
    except (ArithmeticError, ValueError, RuntimeError) as e:
        return {"status": "adaptive_failure", "error": str(e)[:200]}
    names = [t.brief.keys[k] for k in t.brief.y]
    if any(
        set(y) != set(names)
        or any(
            y[k][0] != v["targets"][k][0] or len(y[k]) != len(v["time"]) for k in names
        )
        for v, y in zip(t.rows, curves, strict=True)
    ):
        raise ValueError("Grid or initialization mismatch")
    physical = np.array([np.concatenate([y[k][1:] for y in curves]) for k in names])
    if physical.shape != baseline.shape or not np.isfinite(physical).all():
        return {"status": "nonfinite_or_invalid"}
    sd = np.array([t.data.info["sd"][k] for k in names])
    measured = np.array(
        [np.concatenate([v["targets"][k][1:] for v in t.rows]) for k in names]
    )
    norm = (physical - measured) / sd[:, None]
    offsets = np.cumsum([len(v["time"]) - 1 for v in t.rows])
    loss = float(
        np.mean([np.mean(x * x) for x in np.split(norm, offsets[:-1], axis=1)])
    )
    d = (physical - baseline * t.data.mesh.unit[:, None]) / sd[:, None]
    violations = [
        k
        for k, y in zip(names, physical, strict=True)
        if t.brief.task.domains[k] == "nonnegative" and y.min() < 0
    ]
    return {
        "status": "checked",
        "model_points": d.size,
        "trajectories": len(curves),
        "grid_violations": violations,
        "factor": factor,
        "rk_nmse": result["loss"],
        "adaptive_nmse": loss,
        "delta": loss - result["loss"],
        "rms_sd": float(np.sqrt(np.mean(d * d))),
        "min_sd": float(d.min()),
        "max_sd": float(d.max()),
        "max_abs_sd": float(np.abs(d).max()),
    }


def run(public, root, analysis, pin, dest, *, verify=False):
    if dest.is_symlink() or any(
        dest.resolve().is_relative_to(x.resolve()) for x in (root, analysis, public)
    ):
        raise ValueError("Separate output required")
    index = p.load(analysis / "summary.json", pin)
    metadata = p.load(analysis / "registration.json", index["analysis"])
    train = p.load(root / "training/lock.json", metadata["training"])
    if index["jobs"].keys() != train["jobs"].keys():
        raise ValueError("Partial accounting")
    registry_table = registry.cases(public, train["manifest"])
    trigger = p.save(
        dest / "plan.json",
        {
            "training": metadata["training"],
            "analysis": pin,
            "methods": list(local.ARMS),
            "solver": ids.sha(Path(reintegrate.__file__)),
            "replay": ids.sha(Path(resolution.__file__)),
            "audit": ids.sha(Path(__file__)),
        },
        verify=verify,
    )
    jobs = {}
    totals = Counter()
    for key, v in sorted(index["jobs"].items(), reverse=verify):
        a = p.load(analysis / "cases" / (key + ".json"), v)
        if a["job"] != key or a["analysis"] != index["analysis"]:
            raise ValueError("Changed nomination")
        if not a["local"]["leaders"]:
            continue
        entry = registry_table[key.split("/")[0]]
        problem = load(*registry.public_paths(public, entry))
        home = root / "jobs" / key
        case = p.load(home / "case.json", train["jobs"][key]["decision"])
        if problem.identity != case[
            "inputs"
        ] or problem.identity != registry.packet_identity(public, entry):
            raise ValueError("Changed training inputs")
        points = {}
        labels = {}
        for label in local.ARMS:
            selected = upstream.model(home, case, label)["selected"]
            identity = backup.identity(selected) if selected else None
            factor = (selected or {}).get("result", {}).get("factor", 1)
            if (
                identity != a["arms"][label]["identity"]
                or factor != a["arms"][label]["factor"]
            ):
                raise ValueError("Different equation or precision")
            point_id = p.digest([identity, factor])
            labels[label] = point_id
            points[point_id] = selected
        path = dest / "cases" / (key + ".json")
        tag = {"plan": trigger, "job": key, "training_row": v, "labels": labels}
        if path.exists() and not verify:
            old = p.load(path)
            if any(old[k] != w for k, w in tag.items()):
                raise ValueError("Changed cached point")
            checks = old["checks"]
        else:
            checks = {
                k: inspect(problem.data, pt)
                for k, pt in sorted(points.items(), reverse=verify)
            }
        if checks.keys() != points.keys():
            raise ValueError("Incomplete independent review")
        totals.update(item["status"] for item in checks.values())
        jobs[key] = p.save(path, tag | {"checks": checks}, verify=verify)
    return p.save(
        dest / "summary.json",
        {"plan": trigger, "jobs": jobs, "by_assignment_and_point": dict(totals)},
        verify=verify,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("public", "root", "analysis", "pin", "dest"):
        parser.add_argument("--" + k, type=str if k == "pin" else Path, required=True)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
