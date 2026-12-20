"""Lock conditional fits before forecasting. No past fits or held outcomes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import study
from scripts.cross_response import parents
from scripts.forecast_all import graph
from scripts.graph_panel import panel
from scripts.graph_release import locks
from scripts.shape_response import landmarks

from . import dynamics, search


def identity():
    return {
        "search": search.identity(),
        "panel": panel.identity(),
        "source": {
            p.name: content_hash(p.read_text())
            for p in (Path(__file__), Path(study.__file__))
        },
    }


def _worker(root, path, label, spec):
    text, rows = parents.complement(path, spec)
    subset = path.name + "/" + label
    selected = search.fit(root / subset, text, rows)
    if selected["public"] != spec["public"]:
        raise ValueError("Changed fitting data")
    return (
        subset,
        selected["artifact_sha256"],
        selected["choices"].get("protected") or selected["contract"]["status"],
    )


def train(root, paths, workers=1):
    panel.valid(root, paths)
    with _lock(root):
        plan = parents.manifest(paths)
        code = identity()
        key = locks.pin(root, plan, code)
        records = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [
                pool.submit(_worker, root, path, k, v)
                for path in sorted(paths)
                for k, v in sorted(plan[path.name].items())
            ]
            for finished in as_completed(tasks):
                name, h, label = finished.result()
                print(len(records) + 1, len(tasks), label, name, flush=True)
                records[name] = h
        if code != identity() or plan != parents.manifest(paths):
            raise ValueError("Changed inputs or source")
        return sealed_write(root / "decisions.json", {"plan": key, "records": records})


def verify(root, paths):
    panel.valid(root, paths)
    source = parents.manifest(paths)
    plan = sealed_read(root / "plan.json")
    data = sealed_read(root / "decisions.json")
    if (
        plan["config"] != source
        or plan["source"] != _source_identity()
        or plan["runtime"] != _runtime()
        or plan["code"] != identity()
        or plan["artifact_sha256"] != data["plan"]
    ):
        raise ValueError("Wrong fitted candidate roster or changed implementation")
    chosen = {}
    for name, folds in source.items():
        for part, subset in folds.items():
            key = name + "/" + part
            receipt = sealed_read(root / key / "decision.json")
            if receipt["public"] != subset["public"]:
                raise ValueError("Different fitting subset")
            chosen[key] = receipt["artifact_sha256"]
    if chosen != data["records"]:
        raise ValueError("Changed choices")
    return data


def forecast(fit, requests):
    """Predict using input schedules and starts only, including unseen inputs."""
    c = fit["contract"]
    if c["status"] != "ready":
        return {}
    ids = sorted(requests)
    values = [requests[k] for k in ids]
    pred = {}
    for key in sorted({x for x in fit["choices"].values() if x}):
        model = fit["trials"][key]["model"]
        per = {}
        for name, e in zip(ids, values, strict=True):
            try:
                curve = dynamics.simulate(model, [e])[0]
            except (ValueError, ArithmeticError) as exc:
                per[name] = {"status": "failed", "reason": str(exc)}
                continue
            a = landmarks._start(
                np.asarray(e["time"]), np.asarray(e["inputs"][c["driver"]["driver"]])
            )
            vary = [
                k
                for k in c["unvaried"]
                if any(w != e["inputs"][k][0] for w in e["inputs"][k])
                or e["inputs"][k][0]
                != next(t["origin"] for t in c["extra"] if t["name"] == k)
            ]
            per[name] = {
                "predicted": curve,
                "status": "forecast",
                "warnings": graph.domain_issues([curve], c["domains"]),
                "onset": a,
                "unsupported_changes": vary,
            }
        pred[key] = per
    return {arm: pred.get(key, {}) for arm, key in fit["choices"].items()}


def freeze(root, paths):
    lock = verify(root, paths)
    out = root / "forecasts"
    with _lock(out):
        freezes = {}
        for subset, _, _, requests in study.jobs(paths):
            fit = sealed_read(root / subset / "decision.json")
            digest = content_hash([lock["artifact_sha256"], subset, requests])
            if fit["artifact_sha256"] != lock["records"][subset]:
                raise ValueError("Invalid decision")
            curves = locks.stage(
                out / subset, "curves", digest, lambda f=fit, r=requests: forecast(f, r)
            )
            freezes[subset] = content_hash([digest, curves])
        return sealed_write(
            out / "issued.json", {"fits": lock["artifact_sha256"], "issued": freezes}
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("paths", type=Path, nargs="+")
    q = p.parse_args()
    print(train(q.root, q.paths, q.workers)["artifact_sha256"])
    print(freeze(q.root, q.paths)["artifact_sha256"])
