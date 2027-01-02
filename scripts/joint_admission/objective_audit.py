"""Check both optimization criteria on saved endpoints without taking new steps."""

from __future__ import annotations

import argparse
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path

import numpy as np

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths import integrate
from scripts.information_revision import tables
from scripts.information_revision.intervals import Intervals
from scripts.model_discovery import inputs
from scripts.robust_transfer import models
from scripts.scratch_transfer import registry

from . import features, fit, ledger, method


def scores(t, waves: features.Waves, bounds: dict, f, integrator, theta):
    """Recompute the scalar losses on the optimizer mesh, before all hard checks."""
    coeff = models.allowed(t, f, theta, False)
    x = f.values(integrator.run(coeff)[0], coeff)
    signs = (*t.data.mesh.domains, *f.model.hidden)
    if not np.isfinite(x).all() or any(
        min(x[i]) < 0
        for i, k in enumerate(signs)
        if k in ("stock", "nonnegative", "positive")
    ):
        raise ValueError("Expected a feasible optimizer checkpoint")
    v = x[: len(t.brief.y)]
    terms = t.loss(v)
    d = waves.responses.summary(v)["mean_sq_error"]
    s = waves.report(t, v)["mse"]

    def penalty(value, reference):
        bound = reference + max(0.00005, 0.025 * reference)
        return (24 * max(sqrt(value) - sqrt(bound), 0.0)) ** 2

    out = fsum(
        penalty(a, b)
        for a, b in zip(terms["per_target"], bounds["outputs"], strict=True)
    )
    event = fsum(penalty(a, bounds["worst"]) for a in terms["per_event"])
    mean = penalty(terms["loss"], bounds["mean"])
    shape = penalty(s, bounds["shape"])
    base = terms["loss"] + 0.25 * d
    return {
        "levels": base,
        "joint": base + 0.25 * s + out + event + mean + shape,
        "nmse": terms["loss"],
        "shape_mse": s,
        "matched_mse": d,
        "output_penalty": out,
        "event_penalty": event,
        "mean_penalty": mean,
        "shape_penalty": shape,
    }


def better(x, y):
    """Strict improvement ignoring floating-point ties. Missing pairs stay missing."""
    if x is None or y is None:
        return None
    if not isfinite(x) or not isfinite(y):
        raise ValueError("Non-finite checkpoint")
    return y - x > 1e-10 * max(1.0, abs(x), abs(y))


def _one(root, folder, item, plan, job, kind, i, attempt, t, waves, decisions, cache):
    seed = attempt["offer"]["seed"]
    model = seed["model"]
    f = models.build(t.brief, model, None)
    run = integrate.Integrator(f, t.data.mesh, integrate.CHECK, tangent=True)
    entries = {}
    rows = []
    for name in fit.LOSSES:
        slot = f"{name}.{kind}-{i}"
        z = p.load(folder / "slots" / (slot + ".json"), item["slots"][slot])
        key = ledger.stamp(plan, attempt, name)
        result = p.load(root / "attempts" / (key + ".json"), z["receipt"])
        if z["stamp"] != key or result["plan"] != key or z["plan"] != item["plan"]:
            raise ValueError("Different opportunity")
        options = []
        for q, pt in zip(z["endpoints"], result["audits"], strict=True):
            if q["model"] != model or pt["theta"] != q["result"]["theta"]:
                raise ValueError("Different coefficient vector")
            tag = p.digest([plan["design"], plan["limits"], model, pt["theta"]])
            if tag not in cache:
                cache[tag] = scores(t, waves, plan["limits"], f, run, pt["theta"])
            record = cache[tag]
            options.append(record)
            rows.append(
                {
                    "job": job,
                    "family": kind,
                    "position": i,
                    "source": name,
                    "slot": q["slot"],
                    "accepted": q.get("admissible", False),
                    "chosen": q["slot"] in decisions,
                    "rejected": q["rejected"],
                    "reasons": q.get("reasons", []),
                    **record,
                }
            )
        reported = result["progress"]["best"]
        actual = min((r[name] for r in options), default=None)
        if (actual is None) != (reported is None) or (
            actual is not None
            and not isclose(reported, actual, rel_tol=1e-10, abs_tol=1e-12)
        ):
            raise ValueError("Optimizer objective could not be reproduced")
        entries[name] = {
            name + "_calls": result["work"]["calls"],
            name + "_capped": result["status"] == "trf_0",
            name + "_progress": result["progress"]["recent_material_progress"],
            name + "_termination": result["status"],
            **{
                f"{name}_on_{k}": min((r[k] for r in options), default=None)
                for k in fit.LOSSES
            },
        }
    rates = entries["levels"] | entries["joint"]
    pairs = {
        "job": job,
        "family": kind,
        "position": i,
        "origin": attempt["origin"],
        **rates,
        "joint_better_at_levels": better(
            rates["joint_on_levels"], rates["levels_on_levels"]
        ),
        "levels_better_at_joint": better(
            rates["levels_on_joint"], rates["joint_on_joint"]
        ),
    }
    return pairs, rows


def run(root: Path, pin: str, public: Path, dest: Path, *, verify=False):
    lock = p.load(root / "training/lock.json", pin)
    if lock["method"] != p.digest(method.version()):
        raise ValueError("Unregistered method")
    roster = registry.cases(public, lock["manifest"])
    cache = {}
    peers = []
    points = []
    for job, meta in sorted(lock["jobs"].items()):
        home = root / "jobs" / job
        case = p.load(home / "case.json", meta["decision"])
        c = case["completion"]
        if not c.get("full"):
            continue
        t = inputs.load(*registry.public_paths(public, roster[job.split("/")[0]])).data
        waves = features.Waves(Intervals(t))
        path = home / "full"
        item = p.load(path / "results.json", c["full"]["result"])
        plan = p.load(path / "plan.json", item["plan"])
        if plan["design"] != p.digest([t.brief.task.model_dump(mode="json"), t.rows]):
            raise ValueError("Unexpected numerical input")
        selected = {d["slot"] for d in c["winners"].values() if d}
        for kind, group in plan["proposals"].items():
            for i, a in enumerate(group):
                pair, checks = _one(
                    root, path, item, plan, job, kind, i, a, t, waves, selected, cache
                )
                peers.append(pair)
                points.extend(checks)
    meta = {
        "source": p.sha(Path(__file__)),
        "training": pin,
        "unique_evaluations": len(cache),
        "files": {
            name: tables._csv(dest / (name + ".csv"), values, verify)
            for name, values in (("pairs", peers), ("points", points))
            if values
        },
    }
    return p.save(dest / "index.json", meta, verify=verify)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("root", "pin", "public", "dest"):
        parser.add_argument("--" + k, type=str if k == "pin" else Path, required=True)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
