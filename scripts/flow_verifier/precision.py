"""Independent two-solver check on returns limited by numerical agreement."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.independent_verifier import fixed
from scripts.mechanism_effects import measure, system

from . import (
    adaptive,
    calibration,
    clamp,
    corpus,
    observation,
    readout,
    replay,
    supplement,
)
from .language import Claim


def cohort(pools: dict):
    """Eligibility depends on the evidence class, irrespective of model identity."""
    for key, pool in sorted(pools.items()):
        for slot, row in sorted(pool["models"].items()):
            for i, check in enumerate(row["checks"]):
                if check["kind"] != "opposing_recovery" or check["role"] != "required":
                    continue
                e = check["evidence"]
                if (
                    not e.get("expected")
                    or not all(e["expected"])
                    or e.get("missing_controls", True)
                ):
                    continue
                for actor, steps in e.get("attribution", {}).items():
                    if len(steps) != len(e["expected"]):
                        raise ValueError("Partial intervention evidence")
                    if all(
                        w["pass"]
                        or w["reason"] in {"changed_response", "mesh_uncertain"}
                        for w in steps
                    ):
                        yield key, slot, i, actor


def evaluate_pair(a, b, reference, unit, pair, sign):
    """Compare the two new solvers, retaining the discrepancy to the original fit."""
    if any(a.issues + b.issues):
        return {"pass": False, "reason": "domain", "details": [*a.issues, *b.issues]}
    ya, yb = a.values, b.values
    if (
        ya.shape != yb.shape
        or ya.shape != (3, pair.end + 1)
        or reference.shape != ya[:2].shape
    ):
        raise ValueError("Incompatible trajectories")
    scale = np.maximum(
        unit, np.minimum(np.max(abs(ya), axis=1), np.max(abs(yb), axis=1))
    )
    drift = np.maximum(
        np.max(abs(ya[:2] - reference), axis=1), np.max(abs(yb[:2] - reference), axis=1)
    )
    disagreement = np.max(abs(ya - yb), axis=1)
    results = {
        "between_relative": float(max(disagreement / scale)),
        "from_recorded": float(max(drift)),
        "recorded_relative": float(max(drift / scale[:2])),
    }
    if results["between_relative"] > measure.MESH:
        return results | {"pass": False, "reason": "solver_disagreement"}
    radius = 2 * np.maximum(disagreement, np.r_[drift, 0.0]) + measure.FLOOR * unit
    first = clamp.witness(ya, pair, radius, sign)
    second = clamp.witness(yb, pair, radius, sign)
    both = first["pass"] and second["pass"]
    return results | {
        "rk": first,
        "adaptive": second,
        "radius": radius.tolist(),
        "pass": both,
        "reason": "stable" if both else "insufficient_margin",
    }


def examine(params, inputs, pools, config, inherited, masked=False):
    key, slot, i, actor = params
    j = inputs.jobs[key]
    base = inputs.source.root
    t, program, law = j.public(base)
    t, ctx = replay.armed(t, program, law, config["calibration"], masked)
    r = pools[key]["models"][slot]
    c = r["checks"][i]
    q = Claim(*(c[k] for k in ("kind", "source", "target", "actor", "role")))
    if q not in ctx.steps:
        raise ValueError("Lost registered step")
    cmp = ctx.steps[q]
    sch = cmp.schedule
    before = c["evidence"]
    if before["expected"] != [p["established"] for p in cmp.steps] or sch is None:
        raise ValueError("Different measurements")
    fit = replay.restore(j, base, t, slot)
    sys = (
        system.fitted(t.brief, t.data.mesh, j.fits[slot])
        if slot in j.fits
        else inherited[j.code]
    )
    f = observation.Field.bind(
        sys,
        t.data.mesh,
        fit.r,
        fit.field.starts(fit.theta) if fit.field is not None else None,
    )
    k = t.brief.y.index(q.target)
    unit = float(f.mesh.unit[k])
    curves = fit.predictions[:, k]
    steps = measure.MAX_FACTOR * sys.fine
    result = {
        "pool": key,
        "slot": slot,
        "index": i,
        "actor": actor,
        "baseline": c["status"],
        "steps": steps,
        "points": [],
    }
    try:
        a = observation.solve(
            f, *observation.kernels(f, (actor,)), sch, q.target, steps
        )
        b = adaptive.simulate(f, sch, actor, q.target, steps)
    except ArithmeticError:
        return result | {"all": False, "reason": "integration_failed"}
    for j, p in enumerate(sch.pairs):
        ref = curves[[p.off, p.on], : p.end + 1]
        check = evaluate_pair(a[j], b[j], ref, unit, p, before["expected"][j])
        item = observation.compare(a[j], b[j], unit, steps, ref)
        diag = readout.chart(t, (actor,), p, item)
        result["points"].append(
            {
                "on": p.on,
                "off": p.off,
                "prior": before["attribution"][actor][j]["reason"],
                "chart": diag,
                **check,
            }
        )
    return result | {
        "all": bool(result["points"]) and all(r["pass"] for r in result["points"])
    }


def design(pin):
    return {
        "observations": pin,
        "plan": ids.sha(calibration.PLAN),
        "sources": [ids.sha(Path(p)) for p in (adaptive.__file__, __file__)],
        "scipy": scipy.__version__,
        "methods": ["RK4", "DOP853"],
        "rtol": adaptive.RTOL,
        "atol": adaptive.ATOL,
        "decision_change": False,
    }


def compare(base: Path, dest: Path, receipt: str, *, verify=False):
    config, pools, _ = supplement.load(dest, receipt)
    groups = list(cohort(pools))
    folder = dest / "precision"
    with _lock(folder):
        data = corpus.Inputs.load(base)
        needed = {
            data.jobs[k].code for k, s, _, _ in groups if s not in data.jobs[k].fits
        }
        inherited = (
            {
                code: b.group.build("parent")[0]
                for code, _, b, _ in fixed.records(base)
                if code in needed
            }
            if needed
            else {}
        )
        plan = design(receipt)
        ticket = ids.write(folder / "plan.json", plan)[ids.DIGEST]
        summary = {}
        for n, row in enumerate(sorted(groups, reverse=verify), 1):
            tag = ids.content_hash([ticket, row])

            def solve(row=row):
                return locks.plain(examine(row, data, pools, config, inherited, verify))

            path = folder / "rows" / (tag + ".json")
            if verify:
                payload = solve()
                ids.read(path, ids.content_hash({"plan": tag, "value": payload}))
            else:
                payload = locks.stage(folder / "rows", tag, tag, solve)
            summary[tag] = {
                "digest": ids.sha(path),
                "row": list(row),
                "all": payload["all"],
            }
            print(n, len(groups), *row, payload["all"], flush=True)
        if len(summary) != len(groups) or design(receipt) != plan:
            raise ValueError("Unstable review")
        result = ids.write(folder / "index.json", {"plan": ticket, "results": summary})[
            ids.DIGEST
        ]
        if verify:
            ids.write(folder / "repeat.json", {"receipt": result})
        return result


def load(dest: Path, pools: dict, receipt: str, pin: str):
    folder = dest / "precision"
    ids.read(folder / "repeat.json", ids.content_hash({"receipt": pin}))
    index = ids.read(folder / "index.json", pin)
    plan = index["plan"]
    if ids.content_hash(design(receipt)) != plan:
        raise ValueError("Wrong protocol")
    ids.read(folder / "plan.json", plan)
    required = {ids.content_hash([plan, g]): list(g) for g in cohort(pools)}
    if required != {k: v["row"] for k, v in index["results"].items()}:
        raise ValueError("Missing cases")
    out = []
    for tag, row in index["results"].items():
        path = folder / "rows" / (tag + ".json")
        if ids.sha(path) != row["digest"]:
            raise ValueError("Changed solver output")
        out.append(sealed_read(path)["value"])
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("receipt")
    cli.add_argument("--verify", action="store_true")
    print(compare(**vars(cli.parse_args())))
