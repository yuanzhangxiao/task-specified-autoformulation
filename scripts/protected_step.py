"""Try an audited fraction after a rollback. No further coefficient fitting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.peak_envelope import revision, study

ARMS = revision.ARMS


def fractions(passes):
    """Up to eight dyadic trials then four bisections. No monotonicity claim."""
    high = 1.0
    for k in range(1, 9):
        low = 2.0**-k
        if passes(low):
            break
        high = low
    else:
        return
    for _ in range(4):
        mid = 0.5 * (low + high)
        if passes(mid):
            low = mid
        else:
            high = mid


def explore(root, initial, task, scope, arm):
    best = initial["choices"][arm]
    if best != "base":
        return best, {}, {}
    point = task.point
    base = initial["trials"]["base"]["report"]
    driver = initial["contract"]["driver"]["driver"]
    end = None
    for factor, _ in reversed(revision.SCHEDULE):
        model = initial["trials"][f"{arm}-{factor}"]["model"]
        x = revision.dynamics.vector(task.graph, model["coefficients"])
        if not np.array_equal(point, x):
            end = x
            break
    if end is None:
        return best, {}, {}
    attempts = {}
    models = {}

    def evaluate(a):
        proposal = (1.0 - a) * point + a * end
        proposal = np.clip(proposal, *task.bounds)
        name = f"{arm}-fraction-{round(a * 4096)}"
        pin = content_hash([scope, name, proposal.tolist()])

        def check():
            try:
                r = task.report(proposal)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                return {"review": {"accept": False, "reasons": [str(exc)]}}
            review = revision.evaluate(base, r, driver)
            result = {"review": review, "fraction": a}
            if review["accept"]:
                result.update({"report": r, "model": task.model(proposal)})
            return result

        out = study.locks.stage(root, name, pin, check)
        attempts[name] = {"fraction": a, **out["review"]}
        if out["review"]["accept"]:
            models[name] = out
            return True
        return False

    fractions(evaluate)
    if models:
        best = min(
            models,
            key=lambda k: (
                max(attempts[k]["relative_changes"]),
                models[k]["report"]["stage"]["nmse"],
                k,
            ),
        )
    return best, attempts, {best: models[best]} if models else {}


def adjust(root, trial, rows, pin):
    with _lock(root):

        def refine():
            task = revision.Task(
                trial["contract"], rows, trial["trials"]["base"]["model"]
            )
            keep = {"prior": "base"}
            traces = {}
            models = {
                key: trial["trials"][key] for key in set(trial["choices"].values())
            }
            for arm in ARMS:
                choice, steps, chosen = explore(root, trial, task, pin, arm)
                keep[arm] = choice
                keep["before_" + arm] = trial["choices"][arm]
                traces[arm] = steps
                models.update(chosen)
            return {
                "choices": keep,
                "trials": models,
                "checks": traces,
                "contract": trial["contract"],
                "scientific_assessment": "unresolved",
            }

        return study.locks.stage(root, "result", pin, refine)


def _run(out, source, paths, label, pin, stamp):
    parent = sealed_read(source / label / "result.json")["value"]
    if content_hash(parent) != stamp:
        raise ValueError("Parent mismatch")
    name, k = label.split("/")
    path = next(p for p in paths if p.name == name)
    fold = study.parents.manifest([path])[name][k]
    rows = study.parents.complement(path, fold)[1]
    article = adjust(out / label, parent, rows, content_hash([pin, label, stamp, rows]))
    return label, content_hash(article)


def _score(out, paths, history):
    packets = {}
    steps = {}
    gap = 0.0
    for p in sorted(paths):
        phases = {"omitted": [], "full": []}
        for k, fold in study.parents.manifest([p])[p.name].items():
            name = p.name + "/" + k
            if name not in history["records"]:
                continue
            item = sealed_read(out / name / "issued.json")["value"]
            if content_hash(item) != history["records"][name]:
                raise ValueError("Incomplete forecast")
            gap = max(gap, item["numerical_gap"])
            fitted = sealed_read(out / name / "result.json")["value"]
            contracts = fitted["contract"]
            steps[name] = {
                "choices": fitted["choices"],
                "checks": {a: len(v) for a, v in fitted["checks"].items()},
            }
            rows = study.release.packet(p)[1]
            driver = contracts["driver"]["driver"]
            exact = next(
                (
                    d["events"]
                    for d in study.landmarks.support(rows)
                    if d["driver"] == driver
                ),
                {},
            )
            expected = set(fold["omit"] or [z["trajectory_id"] for z in rows])
            if any(set(table) != expected for table in item["options"].values()):
                raise ValueError("Different comparison set")
            for row in rows:
                i = row["trajectory_id"]
                if i in expected:
                    scores = {
                        a: study.measure.curves(
                            row, contracts["scales"], forecasts[i], exact.get(i)
                        )
                        for a, forecasts in item["options"].items()
                    }
                    phases["full" if k == "full" else "omitted"].append(
                        {
                            "name": i,
                            "fold": k,
                            "scores": scores,
                            "used": list(scores),
                            "failed": [],
                        }
                    )
        if any(phases.values()):
            packets[p.name] = {
                k: {"metrics": study.measure.summary(values), "events": values}
                for k, values in phases.items()
                if values
            }
    return {
        "by_packet": packets,
        "chosen": steps,
        "dop853_gap": gap,
        "issued": history["artifact_sha256"],
    }


def run(root, source, paths, workers):
    if root.resolve().is_relative_to(
        source.resolve()
    ) or source.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use a separate output root")
    study.compact.panel.valid(root, paths)
    with _lock(root):
        origin = study.verify(source, paths)
        pin = study.locks.pin(
            root,
            {"previous": origin["artifact_sha256"]},
            {
                "parent": study.identity(),
                "revision": content_hash(Path(__file__).read_text()),
            },
        )
        jobs = [
            (root, source, paths, key, pin, val)
            for key, val in sorted(origin["records"].items())
        ]
        selected = study._execute(workers, _run, jobs)
        frozen = sealed_write(
            root / "decisions.json", {"plan": pin, "records": selected}
        )
        print("chosen", frozen["artifact_sha256"], flush=True)
        calls = [
            (root, name, frozen["artifact_sha256"], requests, selected[name])
            for name, _, _, requests in study.roster.jobs(paths)
            if name in selected
        ]
        result = study._execute(workers, study._forecast, calls)
        if result.keys() != selected.keys() or study.verify(source, paths) != origin:
            raise ValueError("Incomplete forecasts or changed complements")
        issued = sealed_write(
            root / "forecasts.json",
            {"fit": frozen["artifact_sha256"], "records": result},
        )
        print("issued", issued["artifact_sha256"], flush=True)
        return sealed_write(root / "scores.json", _score(root, paths, issued))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("paths", type=Path, nargs="+")
    args = cli.parse_args()
    print(run(args.root, args.source, args.paths, args.workers)["artifact_sha256"])
