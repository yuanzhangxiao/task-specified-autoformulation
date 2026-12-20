"""Issue forecasts from locked fits. The scorer is a separate command."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import study
from scripts.graph_release import locks

from . import build, forecast, panel


def identity():
    return {
        "code": panel.identity(),
        "forecast": forecast.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in (Path(__file__), Path(study.__file__))
        },
    }


def _key(part, plan, req):
    return {"plan": plan, "decision": part, "requests": content_hash(req)}


def _predict(out, task, subset, digest, req, plan):
    with _lock(out):
        ctx = build.restore(task)
        if ctx["decision"]["artifact_sha256"] != digest:
            raise ValueError("Different choice before prediction")
        bind = _key(digest, plan, req)
        data = locks.stage(
            out,
            "curves",
            content_hash(bind),
            lambda: {label: forecast.one(ctx, e) for label, e in sorted(req.items())},
        )
        return subset, sealed_write(
            out / "receipt.json", bind | {"issued": content_hash(data)}
        )["artifact_sha256"]


def _independent(out, root, paths):
    panel.valid(out, paths)
    if out.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(
        out.resolve()
    ):
        raise ValueError("Forecast directory must be separate from fitting")


def run(root, paths, out, workers):
    _independent(out, root, paths)
    with _lock(out):
        fits = panel.verify(root, paths)
        code = identity()
        plan = locks.pin(out, {"decisions": fits["artifact_sha256"]}, code)
        done = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [
                pool.submit(
                    _predict,
                    out / key,
                    root / key,
                    key,
                    fits["records"][key],
                    req,
                    plan,
                )
                for key, _, _, req in study.jobs(paths)
            ]
            for f in as_completed(jobs):
                key, sha = f.result()
                done[key] = sha
                if len(done) % 10 == 0:
                    print(len(done), len(jobs), key, flush=True)
        if fits != panel.verify(root, paths) or identity() != code:
            raise ValueError("Fit or code changed")
        return sealed_write(out / "issued.json", {"plan": plan, "records": done})


def verify(root, paths, out):
    fits = panel.verify(root, paths)
    plan = sealed_read(out / "plan.json")
    final = sealed_read(out / "issued.json")
    if (
        plan["config"] != {"decisions": fits["artifact_sha256"]}
        or plan["code"] != identity()
        or plan["artifact_sha256"] != final["plan"]
    ):
        raise ValueError("Changed forecast identity")
    keys = {}
    for key, _, _, req in study.jobs(paths):
        bind = _key(fits["records"][key], final["plan"], req)
        record = sealed_read(out / key / "receipt.json")
        data = sealed_read(out / key / "curves.json")
        actual = data["value"]
        if (
            not bind.items() <= record.items()
            or data["plan"] != content_hash(bind)
            or record["issued"] != content_hash(actual)
            or actual.keys() != req.keys()
            or any(actual[k]["design"] != content_hash(r) for k, r in req.items())
        ):
            raise ValueError("Missing or changed request or prediction")
        keys[key] = record["artifact_sha256"]
    if keys != final["records"]:
        raise ValueError("Unverified forecast set")
    return final


if __name__ == "__main__":
    p = panel.parser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    run(a.root, a.paths, a.out, a.workers)
    print(verify(a.root, a.paths, a.out)["artifact_sha256"])
