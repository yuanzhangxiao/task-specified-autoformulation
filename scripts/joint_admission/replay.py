"""Audit active services on the training records and earlier adversarial commands."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths.integrate import inputs
from scripts.graph_completion import validate
from scripts.graph_release import locks
from scripts.guarded_completion import diagnostic
from scripts.information_revision import serve, tables, upstream
from scripts.information_revision.intervals import Intervals
from scripts.model_discovery import inputs as public_data
from scripts.robust_transfer import backup, models
from scripts.scratch_transfer import registry

from . import admit, features, fit, method, policy, proof


def _check(test):
    if not test:
        raise ValueError("Different training point, reuse or witness")


def witnesses(t, source):
    """Reconstruct previously registered histories with their measured starts."""
    first = inputs(t.rows[0])
    clock = first["time"]
    if first["covariates"] or any(r["time"] != clock for r in t.rows):
        raise ValueError("Incompatible old witness")
    starts = [inputs(r)["initial"] for r in t.rows]
    time = clock + [s + (clock[-1] - clock[0]) for s in clock[1:]]
    for row in source["checks"]:
        _check(row["duration"] == time[-1] - time[0])
        drive = row["physical_inputs"]
        _check(set(drive) == set(first["inputs"]) | set(first["auxiliaries"]))
        levels = {
            k: {n: [drive[n]] * len(time) for n in first[k]}
            for k in ("inputs", "auxiliaries")
        }
        for a in row["starts"]:
            _check(a["start"] in starts)
            q = first | levels | {"time": time, "initial": a["start"]}
            yield q, t.brief.keys[row["target"]], a


def _training(t, point):
    v = fit.values(t, point)
    errors = t.loss(v)
    for key, num in errors.items():
        _check(np.allclose(point["result"][key], num, rtol=1e-10, atol=1e-13))
    check = proof.inspect(t, point)
    _check(point.get("boundary", check) == check)
    waves = features.Waves(Intervals(t))
    report = waves.report(t, v)
    _check(report == point.get("shape", report))
    matched = waves.responses.summary(v)
    if "response" in point:
        _check(matched == point["response"]["whole"])
    independent = validate.system(t.brief.keys, point)
    scales = validate.units(t.rows)
    names = independent[0]
    variance = {
        k: float(np.var(np.concatenate([r["targets"][k] for r in t.rows])))
        for k in names
    }
    _check(all(x > 0 for x in variance.values()))
    lo = 0
    events = []
    for row in t.rows:
        schedule = inputs(row)
        hi = lo + len(schedule["time"]) - 1
        original = {
            k: np.r_[schedule["initial"][k], v[j, lo:hi] * scales[0][k]]
            for j, k in enumerate(names)
        }
        other = validate.replay(independent, scales, schedule)
        discrepancy = validate.discrepancy(original, other, variance)
        discrepancy["nmse"] = {
            k: float(np.mean((other[k][1:] - row["targets"][k][1:]) ** 2) / variance[k])
            for k in names
        }
        approx = errors["per_event"][len(events)]
        other_nmse = float(np.mean(list(discrepancy["nmse"].values())))
        # Both scalar scores must obey the reverse triangle inequality in the
        # same units, even at large errors where a fixed NMSE gap misleads.
        _check(
            abs(np.sqrt(other_nmse) - np.sqrt(approx))
            <= discrepancy["rms_sd"] + 1e-10 * max(1.0, np.sqrt(approx))
        )
        events.append(discrepancy)
        lo = hi
    _check(lo == v.shape[1])
    return locks.plain(
        {
            "equations": models.equations(t.brief, point),
            "parameters": point["result"]["theta"],
            "model": point["model"],
            "terms": len(point["model"]["flows"]),
            "mesh": point["result"].get("factor", 1),
            "certificate": check,
            "errors": errors,
            "shape": report,
            "independent": events,
            "responses": matched,
            "numerical_identity": backup.identity(point),
            "units": scales,
            "roles": t.brief.keys,
        }
    )


def _witness(t, route, q, target, old, cache):
    point = route["selected"]
    tag = p.digest([route, q, t.brief.keys, validate.units(t.rows)])
    if tag not in cache:
        ref = validate.replay(
            validate.system(t.brief.keys, point), validate.units(t.rows), q
        )
        forecast, failed = serve.answer(t, route, q)
        cache[tag] = (ref, forecast, failed)
    y, issued, failed = cache[tag]
    output = issued["curve"]["targets"][target]
    return {
        "request": p.digest(q),
        "target": target,
        "earlier_min": old["minimum"],
        "minimum": float(min(y[target])),
        "end": float(y[target][-1]),
        "served_min": min(output),
        "substitute": issued["curve"]["fallback"],
        "served": issued["served"],
        "failures": failed,
    }


def _reassess(t, folder, case, src, evaluated, trials):
    routes = {arm: upstream.model(folder, case, arm) for arm in policy.ARMS}
    baseline = routes[policy.PRIOR]
    reports = {}
    table = []
    for arm, engine in routes.items():
        q = engine["selected"]
        key = p.digest([case["inputs"], backup.identity(q)])
        if key not in evaluated:
            evaluated[key] = _training(t, q)
        report = evaluated[key]
        _check(report["certificate"] == q.get("boundary", report["certificate"]))
        promoted = baseline != engine
        ref = reports.get(policy.PRIOR, report)
        limits = diagnostic.losses(ref["errors"], report["errors"])
        if promoted:
            _check(
                report["certificate"]["verified"]
                and not any(x["violation"] for x in limits.values())
                and not admit.shape_veto(ref["shape"], report["shape"])
            )
        reports[arm] = report | {
            "support": engine["supported"],
            "limits": limits,
            "changed": promoted,
        }
        if src:
            for design, target, old in witnesses(t, src):
                checked = _witness(t, engine, design, target, old, trials)
                if not promoted:
                    _check(
                        checked["minimum"] == old["minimum"]
                        and checked["served"] == old["served"]
                    )
                table.append({"arm": arm, **checked})
    return reports, table


def run(
    root: Path,
    public: Path,
    pin: str,
    dest: Path,
    *,
    history=None,
    index=None,
    verify=False,
):
    lock = p.load(root / "training/lock.json", pin)
    _check(lock["method"] == p.digest(method.version()))
    if bool(history) != bool(index):
        raise ValueError("Need both witness directory and registered digest")
    older = p.load(history / "index.json", index) if index else None
    packets = registry.cases(public, lock["manifest"])
    plan = p.save(
        dest / "plan.json",
        {
            "training": pin,
            "witnesses": index,
            "source": p.sha(Path(__file__)),
            "independent": p.sha(Path(validate.__file__)),
        },
        verify=verify,
    )
    evaluated, cache, files = {}, {}, {}
    rows = []
    for job, entry in sorted(lock["jobs"].items()):
        home = root / "jobs" / job
        case = p.load(home / "case.json", entry["decision"])
        if not case["completion"].get("full"):
            continue
        packet = packets[job.split("/")[0]]
        problem = public_data.load(*registry.public_paths(public, packet))
        _check(problem.identity == case["inputs"] and problem.data.measured.all())
        src = None
        if older and job in older["jobs"]:
            src = p.load(history / job / "boundaries.json", older["jobs"][job])
            old = upstream.model(home, case, policy.PRIOR)
            _check(
                src["job"] == job
                and src["input"] == p.digest([old, problem.identity])
                and src["registration"] == older["plan"]
            )
        reports, table = _reassess(problem.data, home, case, src, evaluated, cache)
        rows.extend({"job": job, **r} for r in table)
        item = {
            "plan": plan,
            "job": job,
            "reports": reports,
            "decision": entry["decision"],
        }
        files[job] = p.save(dest / job / "training.json", item, verify=verify)
    if older and not set(older["jobs"]).issubset(files):
        raise ValueError("Unreviewed archived witness")
    checks = tables._csv(dest / "witnesses.csv", rows, verify) if rows else None
    payload = {
        "plan": plan,
        "jobs": files,
        "witnesses": checks,
        "distinct": len(evaluated),
    }
    seal = p.save(dest / "index.json", payload, verify=verify)
    return {
        "index": seal,
        "assignments": len(files),
        "distinct": len(evaluated),
        "max_sd": max(
            (x["max_sd"] for v in evaluated.values() for x in v["independent"]),
            default=None,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("root", "public", "pin", "dest", "history", "index"):
        parser.add_argument(
            "--" + k,
            required=k not in ("history", "index"),
            type=str if k in ("pin", "index") else Path,
        )
    parser.add_argument("--verify", action="store_true")
    print(p.encode(run(**vars(parser.parse_args()))).decode())


if __name__ == "__main__":
    main()
