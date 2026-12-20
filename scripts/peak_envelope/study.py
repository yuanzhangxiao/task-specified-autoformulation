"""Lock all decisions and predictions before diagnostics on omitted events."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import study as roster
from scripts.closed_response import study as compact
from scripts.cross_response import parents
from scripts.graph_findings import replay
from scripts.graph_release import locks, release
from scripts.shape_response import landmarks, measure

from . import revision


def identity():
    return {
        "parent": compact.identity(),
        "package": {
            p.name: content_hash(p.read_text())
            for p in Path(__file__).parent.glob("*.py")
        },
        "drivers": {
            m.__name__: content_hash(Path(m.__file__).read_text())
            for m in [parents, release, roster, replay, measure, revision.selection]
        },
    }


def fit(root, parent, rows):
    """Give each objective the same initial coefficients and local step caps."""
    par = parent["choices"].get("protected")
    if not par:
        return {"status": "no_parent"}
    model = parent["trials"][par]["model"]
    c = parent["contract"]
    active = c["driver"]["driver"]
    with _lock(root):
        code = identity()
        pin = locks.pin(
            root,
            {"parent": parent["artifact_sha256"], "rows": content_hash(rows)},
            code,
        )

        def compute():
            obj = revision.Task(c, rows, model)
            base = obj.report(obj.point)
            if not base["audit"]["eligible"] or base["stage"]["domains"]:
                raise ValueError("Parent no longer satisfies the original restrictions")
            entries = {"base": {"model": model, "report": base}}
            choices = {"prior": "base"}
            review = {}
            for arm in revision.ARMS:
                initial = obj.point
                series = {}
                for factor, budget in revision.SCHEDULE:
                    label = f"{arm}-{factor}"
                    binding = content_hash([pin, arm, factor, budget, initial.tolist()])

                    def optimize(key=arm, x=initial, grid=factor, cap=budget):
                        return obj.run(key, x, grid, cap)

                    course = locks.stage(root, label, binding, optimize)
                    if course["steps"]:
                        initial = np.array(course["steps"][-1]["point"])
                    after = obj.report(initial)
                    series[label] = after
                    entries[label] = {
                        "report": after,
                        "model": obj.model(initial),
                        "course": course,
                    }
                mark = revision.choose(base, series, active)
                review[arm] = mark
                choices[arm] = mark["winner"] or "base"
                choices["unguarded_" + arm] = label
            return {
                "status": "complete",
                "parent": par,
                "contract": c,
                "choices": choices,
                "trials": entries,
                "reviews": review,
                "objectives": ["target:" + id for id in obj.labels]
                + ["contrast:" + driver + "/" + name for driver, name in obj.matches]
                + ["turn:" + bank.target for bank in obj.banks if bank.items],
                "scientific_assessment": "unresolved",
            }

        result = locks.stage(root, "result", pin, compute)
        if code != identity():
            raise ValueError("Source changed")
        return result


def _worker(root, source, label, path, fold, link):
    fitted = sealed_read(source / label / "decision.json")
    if link != fitted["artifact_sha256"] or fitted["public"] != fold["public"]:
        raise ValueError("Parent failed reproducibility test")
    if not fitted["choices"].get("protected"):
        return label, None
    trial = fit(root / label, fitted, parents.complement(path, fold)[1])
    return label, content_hash(trial)


def _execute(workers, fn, jobs):
    if workers < 1:
        raise ValueError("Need a positive worker count")
    saved = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for item in as_completed([pool.submit(fn, *job) for job in jobs]):
            label, value = item.result()
            if value is not None:
                saved[label] = value
                print(len(saved), label, flush=True)
    return saved


def train(root, source, paths, workers):
    if root.resolve().is_relative_to(
        source.resolve()
    ) or source.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use a separate workspace")
    compact.panel.valid(root, paths)
    old = compact.verify(source, paths)
    manifest = parents.manifest(paths)
    with _lock(root):
        code = identity()
        pin = locks.pin(
            root, {"public": manifest, "source": old["artifact_sha256"]}, code
        )
        jobs = []
        for p in sorted(paths):
            for k, fold in sorted(manifest[p.name].items()):
                label = p.name + "/" + k
                jobs.append((root, source, label, p, fold, old["records"][label]))
        bound = _execute(workers, _worker, jobs)
        if identity() != code or compact.verify(source, paths) != old:
            raise ValueError("Parent study changed")
        return sealed_write(
            root / "decisions.json", {"plan": pin, "tasks": len(jobs), "records": bound}
        )


def verify(root, paths):
    plan = sealed_read(root / "plan.json")
    lock = sealed_read(root / "decisions.json")
    public = parents.manifest(paths)
    if (
        plan["config"]["public"] != public
        or lock["plan"] != plan["artifact_sha256"]
        or plan["code"] != identity()
    ):
        raise ValueError("Different fitting complements or changes to code")
    return lock


def _forecast(root, label, key, requests, stamp):
    dest = root / label
    choice = sealed_read(dest / "result.json")["value"]
    if content_hash(choice) != stamp:
        raise ValueError("Different model after selection")

    def compute():
        options = compact.forecast(choice, requests)
        worst = 0.0
        cache = {}
        for arm, ref in choice["choices"].items():
            for event, item in options[arm].items():
                if item["status"] != "forecast":
                    raise ValueError("No numerical trajectory")
                if (ref, event) in cache:
                    continue
                model = choice["trials"][ref]["model"]
                other = replay.pulse(model, requests[event])
                err = replay.difference(
                    item["predicted"], other, choice["contract"]["scales"]
                )
                gap = max(err.values())
                if gap > 1.0e-3:
                    raise ValueError("Independent replay disagrees")
                cache[(ref, event)] = gap
                worst = max(worst, gap)
        return {"options": options, "numerical_gap": worst}

    with _lock(dest):
        token = content_hash([key, label, stamp, requests])
        trial = locks.stage(dest, "issued", token, compute)
    return label, content_hash(trial)


def issue(root, paths, workers):
    with _lock(root):
        lock = verify(root, paths)
        key = lock["artifact_sha256"]
        jobs = [
            (root, label, key, requests, lock["records"][label])
            for label, _, _, requests in roster.jobs(paths)
            if label in lock["records"]
        ]
        answers = _execute(workers, _forecast, jobs)
        if set(answers) != set(lock["records"]):
            raise ValueError("Incomplete forecasts")
        return sealed_write(
            root / "forecasts.json", {"decisions": key, "records": answers}
        )


def score(root, paths):
    with _lock(root):
        lock = verify(root, paths)
        issued = sealed_read(root / "forecasts.json")
        if issued["decisions"] != lock["artifact_sha256"] or set(
            issued["records"]
        ) != set(lock["records"]):
            raise ValueError("Missing forecast or decision")
        overview = {}
        checks = {}
        largest = 0.0
        for path in paths:
            groups = {"full": [], "omitted": []}
            for key, fold in parents.manifest([path])[path.name].items():
                name = path.name + "/" + key
                if name not in lock["records"]:
                    continue
                trial = sealed_read(root / name / "result.json")["value"]
                predictions = sealed_read(root / name / "issued.json")["value"]
                if (
                    content_hash(trial) != lock["records"][name]
                    or content_hash(predictions) != issued["records"][name]
                ):
                    raise ValueError("Fit or predictions changed")
                largest = max(largest, predictions["numerical_gap"])
                checks[name] = trial["choices"]
                raw = predictions["options"]
                scales = trial["contract"]["scales"]
                driver = trial["contract"]["driver"]["driver"]
                rows = release.packet(path)[1]
                cases = {r["trajectory_id"]: r for r in rows}
                if any(set(a) != set(fold["omit"] or cases) for a in raw.values()):
                    raise ValueError("Unexpected events")
                for i in sorted(raw["prior"]):
                    r = cases[i]
                    pulse = next(
                        (
                            s["events"].get(i)
                            for s in landmarks.support(rows)
                            if s["driver"] == driver
                        ),
                        None,
                    )
                    scores = {
                        a: measure.curves(r, scales, table[i], pulse)
                        for a, table in raw.items()
                    }
                    groups["full" if key == "full" else "omitted"].append(
                        {
                            "fold": key,
                            "name": i,
                            "scores": scores,
                            "used": list(raw),
                            "failed": [],
                        }
                    )
            if any(groups.values()):
                overview[path.name] = {
                    a: {"events": items, "metrics": measure.summary(items)}
                    for a, items in groups.items()
                    if items
                }
        return sealed_write(
            root / "scores.json",
            {
                "forecasts": issued["artifact_sha256"],
                "by_packet": overview,
                "chosen": checks,
                "dop853_gap": largest,
            },
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("paths", type=Path, nargs="+")
    args = cli.parse_args()
    for name, record in (
        ("fit", lambda: train(args.root, args.source, args.paths, args.workers)),
        ("issue", lambda: issue(args.root, args.paths, args.workers)),
        ("score", lambda: score(args.root, args.paths)),
    ):
        print(name, record()["artifact_sha256"], flush=True)


if __name__ == "__main__":
    main()
