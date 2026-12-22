"""One bounded training-only restart per structural single_edit selection.

Protocol fixed before this diagnostic. Keep the incumbent graph and its original
box, removing just the inserted coordinates from the structural slot. Charge
the incumbent and deleted point to the same 36 calls. Freeze the objective
weight, reversals, anchored guards and local caps at the incumbent. Try the
deleted vector first. If unsafe, take one constrained step from the incumbent
toward it (squared Euclidean distance in normalized coordinates). Check that
projection and up to seven halvings toward zero. Start cold if none is safe.

Continue the original shape objective and step policy from this start, retaining
at most three distinct improving checkpoints. Audit against the original
commitments and both replay grids. Record any admissible replacement as well
as the usual preferred candidate. Require all common new complete features
and individual checks, and NMSE no worse than the structural choice plus
min(1e-4, 5% of its loss) and roundoff on EACH grid. No change to any decision.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.fit_protection import ROUND_OFF
from autoformalism.staged_topology import content_hash
from scripts import orion_feature_contribution as removal
from scripts import orion_feature_fit as solver
from scripts import orion_feature_prune as prune
from scripts.coupled_revision import numeric, system, trial
from scripts.feature_revision import cohort, experiment, fit, select
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import policy
from scripts.shape_screen import assemble


def _box(study, local, parent, group, selected):
    """Invert the insertion, including a lag inserted before older term gains."""
    mode, rule = selected["mode"], selected["rule"]
    _, start, route, ids, steps = fit.coordinates(local, parent, group, mode)
    if (
        route != rule["route"]
        or system.shift(start, ids, steps, selected["z"]) != rule["model"]
    ):
        raise ValueError("Changed selected checkpoint")
    reduced = removal._remove(study.team.law, parent, selected)
    n = len(parent["model"]["point"])
    cut = n if mode == "term" else len(study.team.law.point)
    width = len(start["point"]) - n
    retained = [
        (j if j < cut else j - width, r, z)
        for j, r, z in zip(ids, steps, selected["z"], strict=True)
        if j < cut or j >= cut + width
    ]
    coords = [v[0] for v in retained]
    radii = np.array([v[1] for v in retained])
    warm = np.array([v[2] for v in retained])
    _, _, _, old, span = fit.coordinates(local, parent, group, "refit")
    box = dict(zip(old, span, strict=True))
    if (
        any(box.get(j) != r for j, r, _ in retained)
        or system.shift(parent["model"], coords, radii, warm) != reduced
    ):
        raise ValueError("Surviving bounds or coefficients changed")
    return coords, radii, warm


def _project(ref, caps, warm):
    """Find a nearby direction using the existing constrained quadratic kernel."""
    residual = np.column_stack((-warm, np.eye(len(warm))))
    t = ref.trial
    distance = replace(t.point, loss=residual.T @ residual)
    return solver.base._step(replace(t, point=distance), caps, 1.0)


def _solve(rows, targets, evaluate, focus, refs, warm, limit=trial.LIMIT):
    """The original solver has no separate protected anchor and initial point."""
    if (
        not 1 <= limit <= trial.LIMIT
        or not np.isfinite(warm).all()
        or np.any(abs(warm) > 1)
    ):
        raise ValueError("Invalid restart or budget")
    panel = solver._Panel(rows, targets)
    panel.sd = np.array([panel.obs[:, j].copy().std() for j in range(len(targets))])
    _, room = solver.aligned._headroom(panel, refs)
    groups, protected = solver._nominations(panel, focus, refs)
    pairs, prior = solver._contrasts(panel, refs)
    levels = solver.base._levels(panel)
    kept = []
    info = {"calls": 0, "failures": 0, "start": None, "accepted": 0}
    weight = None

    def finish(stop):
        return info | {
            "stop": stop,
            "checkpoints": [v.trial.point.z.tolist() for v in kept],
        }

    def run(z):
        nonlocal weight
        if info["calls"] >= limit:
            raise RuntimeError("Exceeded restart budget")
        info["calls"] += 1
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                v, weight = solver._measure(
                    panel, groups, pairs, levels, z, evaluate(z), weight
                )
                return v
        except ArithmeticError:
            info["failures"] += 1
            return None

    ref = run(None)
    if ref is None:
        return finish("invalid_origin")
    point = ref.trial.point
    if warm.shape != point.z.shape:
        raise ValueError("Restart dimension changed")
    protected.update(ref.passed)
    caps = solver._ceilings(ref, room, prior)
    if np.any(caps <= 0) or ref.loss <= 1e-14 or ref.hits == len(focus):
        return finish("no_direction_or_ceiling")

    def safe(v):
        return (
            v is not None
            and protected <= v.passed
            and v.trial.point.misses <= point.misses
            and v.trial.point.retained >= point.retained
            and np.all(solver.base._matrices(v.trial)[:, 0, 0] <= caps)
        )

    def retain(v):
        if not safe(v) or (
            v.hits <= ref.hits
            and (v.loss >= ref.loss or v.trial.point.cost >= point.cost)
        ):
            return False
        z = v.trial.point.z
        for i, q in enumerate(kept):
            if np.max(abs(q.trial.point.z - z)) <= 1e-3 * np.max(abs(z)):
                kept[i] = min(v, q, key=solver._Fit.rank)
                break
        else:
            kept.append(v)
        kept.sort(key=solver._Fit.rank)
        del kept[3:]
        return True

    current = ref
    if np.any(warm) and info["calls"] < limit:
        v = run(warm)
        if safe(v):
            current = v
            info["start"] = "deletion"
        elif info["calls"] < limit:
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    proposal = np.clip(_project(ref, caps, warm), -1, 1)
            except (ArithmeticError, np.linalg.LinAlgError):
                proposal = None
            if (
                proposal is not None
                and np.isfinite(proposal).all()
                and np.any(proposal)
            ):
                for i in range(8):
                    if info["calls"] >= limit:
                        break
                    v = run(proposal * 2.0**-i)
                    if safe(v):
                        current = v
                        info.update(start="projection", halvings=i)
                        break
    if current is ref:
        info["start"] = "cold_fallback"
    else:
        retain(current)
    info.update(start_z=current.trial.point.z.tolist(), initial_calls=info["calls"])
    radius, stop = 1.0, "budget"
    while info["calls"] < limit:
        budget = limit - 2 if info["accepted"] and limit >= 6 else limit
        if info["calls"] >= budget:
            break
        p = current.trial.point
        if current.loss <= 1e-12:
            stop = "small_residual"
            break
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                step = solver.base._step(current.trial, caps, radius)
        except (ArithmeticError, np.linalg.LinAlgError):
            return finish("unresolved_quadratic")
        if not np.isfinite(step).all():
            return finish("unresolved_quadratic")
        for _ in range(10):
            z = np.clip(p.z + step, -1, 1)
            delta = np.r_[1, z - p.z]
            expected = p.cost - float(delta @ p.loss @ delta)
            if (
                not np.isfinite(expected)
                or expected <= max(1e-14, 1e-10 * p.cost)
                or not np.any(z)
                or info["calls"] >= budget
            ):
                break
            v = run(z)
            if v is not None and v.rank() < current.rank() and retain(v):
                current = v
                info["accepted"] += 1
                radius = (
                    min(1.0, 1.5 * radius)
                    if p.cost - v.trial.point.cost > 0.7 * expected
                    else radius / 2
                )
                break
            step *= 0.5
        if current.trial.point is p:
            if info["calls"] < budget:
                stop = "no_verified_step"
            break
    if kept:
        for fraction in (0.5, 0.125):
            z = current.trial.point.z * fraction
            if (
                info["calls"] < limit
                and np.any(z)
                and not any(np.array_equal(z, q.trial.point.z) for q in kept)
            ):
                retain(run(z))
    return finish(stop)


def _result(selected, candidate):
    """Separate admissibility, identity of gains and near-equivalence in error."""
    d = prune._compare(selected, candidate)
    if d["status"] != "assessed":
        return d | {"replacement": False}
    delta = d.pop("removal_delta")
    allowed = {
        k: min(policy.ABS, policy.REL * selected["grids"][k]["nmse"]) + ROUND_OFF
        for k in removal.GRIDS
    }
    same = d["admissible_with_all_gains"] and not d["individual_gains_lost"]
    match = all(delta[k] <= allowed[k] for k in removal.GRIDS)
    return d | {
        "nmse_above_edit": delta,
        "allowed_increase": allowed,
        "near": match,
        "all_gains_and_admitted": same,
        "replacement": same and match,
    }


def _packet(panel, name, decision, group, selected):
    ref = panel.refs[name]
    saved, rows, proof, study, anchors = experiment.baseline(
        panel.root,
        panel.public,
        name,
        ref,
        panel.prior["plan"],
        panel.prior["tasks"][name],
    )
    grid = saved["prefix"]["grid"]
    if saved["artifact_sha256"] != decision["source"] or grid != decision["grid"]:
        raise ValueError("Changed parent or grid")
    study, local, proof, parent, refs, coarse = experiment.restore(
        study, proof, saved, anchors, False
    )
    coords, steps, warm = _box(study, local, parent, group, selected)
    rule = selected["rule"]
    args = study, proof, group, refs, coarse
    full = prune._assess(
        *args, rule, grid, selected["mode"], saved=decision["choices"][rule["choice"]]
    )
    if not full["passes"] or full["gains"] != selected["gains"]:
        raise ValueError("Changed selected model")
    origin = saved["result"]["rule"]
    law = numeric.bundle(local.team, parent["model"])
    if coords:
        engine = numeric.Engine(law, grid["fit"], coords, steps)
        result = _solve(rows, law.targets, engine, group["focus"], refs, warm)
        if (
            not 1 <= result["calls"] == engine.calls <= trial.LIMIT
            or len(result["checkpoints"]) > 3
        ):
            raise ValueError("Budget mismatch")
        result["extra"] = engine.forward.calls if engine.forward else 0
    else:
        result = {
            "calls": 0,
            "extra": 0,
            "checkpoints": [],
            "stop": "no_survivors",
            "start": None,
        }
    checks = []
    for j, z in enumerate(result["checkpoints"]):
        model = system.shift(origin["model"], coords, steps, z)
        candidate = origin | {"model": model, "choice": f"restart-{j}"}
        cohort._check_cost(origin, candidate, "refit")
        verified = prune._assess(*args, candidate, grid, "refit")
        checks.append({"assessment": verified, "comparison": _result(full, verified)})
    passed = [i for i, c in enumerate(checks) if c["assessment"]["passes"]]

    def preference(i):
        a = checks[i]["assessment"]
        return select.preference(
            a | {"nmse": a["grids"]["fine"]["nmse"], "rule": {"choice": f"restart-{i}"}}
        )

    return {
        "choice": rule["choice"],
        "mode": selected["mode"],
        "kind": group["kind"],
        "column": group["output"],
        "focus": group["focus"],
        "coords": coords,
        "steps": steps.tolist(),
        "deleted_z": warm.tolist(),
        "fit": result,
        "selected": full,
        "checks": checks,
        "preferred": min(passed, key=preference, default=None),
        "admitted": bool(passed),
        "all_complete": any(
            c["comparison"]["admissible_with_all_gains"] for c in checks
        ),
        "all_gains": any(c["comparison"].get("all_gains_and_admitted") for c in checks),
        "replacement": any(c["comparison"]["replacement"] for c in checks),
    }


def _task(panel, dest, pin, name):
    tag = panel.refs[name]["public"]
    _, rows = assemble.read_public(panel.public / name, tag)
    _, decision, ranking, _ = cohort.case(panel, name)
    if len(rows) != decision["events"]:
        raise ValueError("Different training inputs")
    selected = decision["decisions"].get(prune.POLICY, {}).get("selected")
    if selected is None or selected["mode"] == "refit":
        return None
    group = ranking["groups"][selected["index"]]
    key = content_hash([pin, tag, decision["artifact_sha256"]])
    return locks.stage(
        dest, tag, key, partial(_packet, panel, name, decision, group, selected)
    )


def _identity():
    return removal._identity() | {
        "restart": content_hash(Path(__file__).read_text()),
        "restart_dependencies": {
            m.__name__: content_hash(Path(m.__file__).read_text())
            for m in (
                cohort,
                policy,
                prune,
                prune.audit,
                prune.review,
                system,
                trial,
                solver,
                solver.base,
                solver.aligned,
            )
        },
    }


def diagnose(root: Path, source: Path, dest: Path):
    """Freeze before calling the solver. Resume only verified complete cases."""
    public = root / "inputs"
    cold.separate(dest, [root, source])
    with _lock(dest):
        refs, prior, manifest = removal._source(
            root, public, source, cached=(dest / "plan.json").is_file()
        )
        panel = cohort.Panel(root, public, source, refs, prior, manifest, True, False)
        code = _identity()
        pin = locks.pin(
            dest,
            {
                "protocol": __doc__,
                "limit": trial.LIMIT,
                "policy": prune.POLICY,
                "comparison": manifest["artifact_sha256"],
            },
            code,
        )
        tasks = {}
        for name in sorted(refs):
            item = _task(panel, dest, pin, name)
            if item is not None:
                tasks[refs[name]["public"]] = item
                print(refs[name]["public"][:8], item["fit"]["calls"], flush=True)
        if code != _identity() or (refs, prior, manifest) != removal._source(
            root, public, source, cached=True
        ):
            raise ValueError("Changed source")
        totals = {
            k: sum(v[k] for v in tasks.values())
            for k in ("admitted", "all_complete", "all_gains", "replacement")
        }
        totals.update(
            packets=len(refs),
            structural=len(tasks),
            calls=sum(t["fit"]["calls"] for t in tasks.values()),
            extra=sum(t["fit"]["extra"] for t in tasks.values()),
            audits=sum(len(t["checks"]) for t in tasks.values()),
        )
        return sealed_write(
            dest / "summary.json", {"plan": pin, "tasks": tasks, "totals": totals}
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "experiment", "dest"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = diagnose(args.root, args.experiment, args.dest)
    print(
        json.dumps(
            {"digest": result["artifact_sha256"], **result["totals"]}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
