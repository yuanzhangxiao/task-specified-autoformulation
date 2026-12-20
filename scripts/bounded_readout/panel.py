"""Fit corrections, seal forecasts, then compare the same bounded-source controls."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.graph_choice import selection
from scripts.graph_release import locks, release
from scripts.orion_pressure import __main__ as history

from . import refit


def identity():
    return {
        "base": {k: f.identity() for k, f in refit.FAMILIES.items()},
        "pressure": history.implementation(),
        "revision": {
            p.name: content_hash(p.read_text())
            for p in sorted(Path(__file__).parent.glob("*.py"))
        }
        | {
            m.__name__: content_hash(Path(m.__file__).read_text())
            for m in (selection, parents, release, parents.orion_complements)
        },
    }


def choose(records):
    """Choose by training risk independently within each refitting arm."""
    methods = {}
    for a in ("initial", *refit.ARMS):
        candidates = [f"{a}-{k}" for k in refit.FAMILIES]
        if not all(k in records for k in candidates):
            raise ValueError("Incomplete paired trial")
        valid = [key for key in candidates if "model" in records[key]]
        if len(valid) == 2:
            methods[a] = min(
                valid, key=lambda k: selection.risk(records[k]["model"])["risk"]
            )
    if "initial" not in methods:
        raise ValueError("Need two complete starting fits")
    first = [k for k in records if k.startswith("initial-")]
    # A retrospective diagnostic, never a replacement for the locked scores.
    methods["smallest_bound"] = min(
        first,
        key=lambda k: (
            records[k]["evidence"]["max_error_bound"],
            selection.risk(records[k]["model"])["risk"],
            k,
        ),
    )
    return methods


def run_branch(root, group, matched, key, pin):
    start = matched.initial
    stages = []
    for factor, budget in refit.SCHEDULE:
        label = f"{group}-{key}-{factor}"
        ref = content_hash([pin, label, stages])

        def step(guess=start, f=factor, size=budget):
            try:
                return matched.step(key, guess, f, size)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                return {"error": str(exc)}

        trial = locks.stage(root, label, ref, step)
        stages.append(trial)
        if "error" in trial:
            return {"failure": trial["error"], "stages": stages}
        start = trial["point"]
    try:
        model = matched.candidate(key, stages)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        return {"failure": str(exc), "stages": stages}
    return {
        "model": model,
        "evidence": refit.audit(matched.data, matched.family, model),
    }


def fit_family(root, group, model, rows, scope):
    """Operate only on the corresponding training complement."""
    family = refit.FAMILIES[group]
    src, target, scales, raw = family.prepare(rows)
    data, signs = family.phase._oriented(raw)
    if [src, target, scales, list(signs)] != [
        model[k] for k in ("input", "target", "scales", "orientation")
    ]:
        raise ValueError("Different training origin")
    if model["artifact_sha256"] != content_hash(
        {k: v for k, v in model.items() if k != "artifact_sha256"}
    ):
        raise ValueError("Changed model")
    solver = refit.Matched(family, data, model)
    records = {
        "initial-" + group: {
            "model": model,
            "evidence": refit.audit(data, family, model),
        }
    }
    for arm in refit.ARMS:
        records[arm + "-" + group] = run_branch(root, group, solver, arm, scope)
    return records


def _job(dest, name, rows, initial, plan):
    pin = content_hash([plan, name, rows, initial])

    def calculate():
        trials = {}
        for group, model in initial.items():
            trials.update(fit_family(dest, group, model, rows, pin))
        return {"records": trials, "chosen": choose(trials)}

    with _lock(dest):
        result = locks.stage(dest, "decision", pin, calculate)
        if result["chosen"] != choose(result["records"]):
            raise ValueError("Changed readout decision")
    return name, content_hash(result)


def _setup(root, paths, sources):
    if not paths or set(sources) != set(refit.FAMILIES):
        raise ValueError("Need public tasks and both control fits")
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in [*paths, *sources.values()]
    ):
        raise ValueError("Keep refits separate from all sources")
    public = parents.manifest(paths)
    prior = {}
    for group, source in sources.items():
        lock, manifest = history.frozen(source)
        if public != manifest:
            raise ValueError("Fitting sets differ across panels")
        prior[group] = lock
    return public, prior


def fit(root, paths, sources, workers=1):
    if workers < 1:
        raise ValueError("Expected positive worker count")
    public, prior = _setup(root, paths, sources)
    code = identity()
    with _lock(root):
        pin = locks.pin(
            root,
            {
                "public": public,
                "initial": {k: v["artifact_sha256"] for k, v in prior.items()},
                "schedule": refit.SCHEDULE,
                "arms": refit.ARMS,
            },
            code,
        )
        jobs = []
        for p in sorted(paths):
            for key, fold in sorted(public[p.name].items()):
                label = p.name + "/" + key
                rows = parents.complement(p, fold)[1]
                m = {
                    k: history.load_model(src, prior[k], p.name, key, fold)
                    for k, src in sources.items()
                }
                jobs.append((root / label, label, rows, m, pin))
        results = {}

        def collect(result):
            name, stamp = result
            results[name] = stamp
            print(len(results), len(jobs), name, flush=True)

        if workers == 1:
            for job in jobs:
                collect(_job(*job))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for proc in as_completed([pool.submit(_job, *job) for job in jobs]):
                    collect(proc.result())
        if identity() != code or _setup(root, paths, sources) != (public, prior):
            raise ValueError("Study changed during refit")
        return sealed_write(root / "decisions.json", {"plan": pin, "records": results})


def read_decision(root, lock, label):
    decision = sealed_read(root / label / "decision.json")["value"]
    if (
        content_hash(decision) != lock["records"][label]
        or choose(decision["records"]) != decision["chosen"]
    ):
        raise ValueError("Changed decision")
    return decision


def predict(decision, request):
    """No held observations or previous predictions are used as covariates."""
    attempts = {}
    for k, item in decision["records"].items():
        m = item.get("model")
        if m is None:
            attempts[k] = {"failure": item["failure"]}
            continue
        family = refit.FAMILIES[k.split("-")[1]]
        try:
            y = family.predict(m, request)[m["target"]]
            if (
                len(y) != len(request["time"])
                or not np.isfinite(y).all()
                or y[0] != request["initial"][m["target"]]
            ):
                raise ValueError("Invalid public forecast")
            attempts[k] = {"values": y}
        except (ArithmeticError, ValueError) as exc:
            attempts[k] = {"failure": str(exc)}
    return {"attempts": attempts, "chosen": decision["chosen"]}


def issue(root, paths):
    with _lock(root):
        args = sealed_read(root / "plan.json")
        decisions = sealed_read(root / "decisions.json")
        public = parents.manifest(paths)
        if (
            decisions["plan"] != args["artifact_sha256"]
            or public != args["config"]["public"]
            or identity() != args["code"]
        ):
            raise ValueError("Inconsistent study")
        lock = decisions["artifact_sha256"]
        records = {}
        for p in sorted(paths):
            design = {r["trajectory_id"]: inputs(r) for r in release.packet(p)[1]}
            for key, fold in public[p.name].items():
                label = p.name + "/" + key
                record = read_decision(root, decisions, label)
                ex = {n: design[n] for n in (fold["omit"] or sorted(design))}
                pin = content_hash([lock, label, ex])
                rows = locks.stage(
                    root / label,
                    "forecasts",
                    pin,
                    lambda r=record, x=ex: {
                        n: predict(r, request) for n, request in x.items()
                    },
                )
                records[label] = content_hash(rows)
        return sealed_write(root / "issued.json", {"lock": lock, "records": records})
