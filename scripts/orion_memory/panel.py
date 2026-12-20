"""Training-only memory study. Freeze whole-event omissions before scoring."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import fmean, median

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts import orion_complements
from scripts.cross_response import parents
from scripts.forecast_all import reference
from scripts.graph_release import locks, release

from . import model

ARMS = (*model.POLICY["routes"], "linear")


def plan(root, paths, base):
    if base is not None and (
        root.resolve().is_relative_to(base.resolve())
        or base.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Keep parent study separate")
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in paths
    ):
        raise ValueError("Use separate packet and output directories")
    cases = parents.manifest(paths)
    code = model.identity() | {
        m.__name__: content_hash(Path(m.__file__).read_text())
        for m in [
            orion_complements,
            parents,
            release,
            release.orion_training,
            release.panel,
            reference,
            reference.language,
            reference.joint.prose_reader,
        ]
    }
    pin = locks.pin(
        root,
        {
            "public": cases,
            "arms": list(ARMS),
            "policy": model.POLICY,
            "loss": "Mean per-event post-start MSE normalized by fitting variance",
        },
        code,
    )
    return pin, cases


def _worker(job):
    root, p, k, fold, pin, base = job
    destination = root / p.name / k
    start = time.perf_counter()
    prompt, rows = parents.complement(p, fold)
    src, target, s, _ = model.prepare(rows)
    scope = reference.roles(prompt, rows)
    if (
        scope["domains"].get(target) not in (None, "unrestricted", "unspecified")
        or src not in scope["permitted"][target]
    ):
        raise ValueError("Incompatible signed command contract")
    try:
        result = model.comparison(
            rows, checkpoint=destination / "fits", parent_checkpoint=prior(base, p, k)
        )
    except ValueError as exc:
        if str(exc) != "Need sustained oscillation evidence at constant command":
            raise
        result = {
            "models": {a: {"failure": str(exc)} for a in ARMS[:-1]},
            "evaluations": 0,
        }
    entry = {
        "public": fold["public"],
        "target": target,
        "sd": s["output"],
        "models": result["models"] | {"linear": reference.fit(scope, rows)},
        "comparison": content_hash(result) if "seals" in result else None,
        "evaluations": result["evaluations"],
    }
    decision = locks.stage(destination, "decision", pin, lambda: entry)
    if decision != entry:
        raise ValueError("Different models on resume")
    print(p.name, k, "complete", f"{time.perf_counter() - start:.2f}s", flush=True)
    return p.name, k, content_hash(entry)


def prior(base, p, k):
    return None if base is None else base / p.name / k / "fits"


def train(root: Path, paths: list[Path], workers: int = 1, *, base=None) -> dict:
    if workers not in (1, 2, 3, 4):
        raise ValueError("Expected between one and four workers")
    with _lock(root):
        pin, cases = plan(root, paths, base)
        jobs = [
            (root, p, k, fold, pin, base)
            for p in sorted(paths)
            for k, fold in sorted(cases[p.name].items())
        ]
        if workers == 1:
            result = list(map(_worker, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                result = list(pool.map(_worker, jobs))
        if pin != plan(root, paths, base)[0]:
            raise ValueError("Study changed during fitting")
        records = {n: {} for n in cases}
        for n, k, digest in result:
            records[n][k] = digest
        return sealed_write(root / "decisions.json", {"plan": pin, "records": records})


def _load(root, paths, base):
    pin, cases = plan(root, paths, base)
    lock = sealed_read(root / "decisions.json")
    if pin != lock["plan"] or cases.keys() != lock["records"].keys():
        raise ValueError("Unverified study")
    data = {}
    for p in paths:
        n = p.name
        data[n] = {}
        if cases[n].keys() != lock["records"][n].keys():
            raise ValueError("Missing fold")
        for k, fold in cases[n].items():
            directory = root / n / k
            saved = sealed_read(directory / "decision.json")
            item = saved["value"]
            if (
                saved["plan"] != pin
                or item["public"] != fold["public"]
                or content_hash(item) != lock["records"][n][k]
            ):
                raise ValueError("Changed decision")
            if item["comparison"] is not None:
                fit = directory / "fits"
                result = sealed_read(fit / "comparison.json")["value"]
                if content_hash(result) != item["comparison"] or result[
                    "training"
                ] != content_hash(parents.complement(p, fold)[1]):
                    raise ValueError("Different optimizer receipt")
                model.verify_history(
                    fit, result, parents.complement(p, fold)[1], prior(base, p, k)
                )
                if any(item["models"][a] != m for a, m in result["models"].items()):
                    raise ValueError("Changed selected model")
            data[n][k] = item
    return cases, data, lock["artifact_sha256"]


def _issue(decision, request):
    arms = {}
    target = decision["target"]
    for arm in ARMS:
        item = decision["models"][arm]
        try:
            if "failure" in item:
                raise ValueError(item["failure"])
            fn = reference.predict if arm == "linear" else model.predict
            curves = fn(item, request)
            y = curves[target]
            if (
                len(y) != len(request["time"])
                or y[0] != request["initial"][target]
                or not np.isfinite(y).all()
            ):
                raise ValueError("Invalid response")
            arms[arm] = {"predicted": curves}
        except (ArithmeticError, ValueError) as exc:
            arms[arm] = {"error": str(exc)}
    return {"request": content_hash(request), "arms": arms}


def freeze(root: Path, paths: list[Path], *, base=None) -> dict:
    with _lock(root):
        cases, data, parent = _load(root, paths, base)
        records = {}
        for p in paths:
            n = p.name
            records[n] = {}
            requests = {r["trajectory_id"]: inputs(r) for r in release.packet(p)[1]}
            for k, fold in cases[n].items():
                for i in fold["omit"]:
                    req = requests[i]
                    response = locks.stage(
                        root / n / k,
                        "forecast-" + content_hash(i),
                        content_hash([parent, n, k, i, req]),
                        partial(_issue, data[n][k], req),
                    )
                    if response["request"] != content_hash(req):
                        raise ValueError("Changed forecast request")
                    records[n][i] = {"fold": k, **response}
            if records[n].keys() != requests.keys():
                raise ValueError("Missing request")
        return sealed_write(
            root / "predictions.json", {"decisions": parent, "records": records}
        )


def score(root: Path, paths: list[Path], *, base=None) -> dict:
    with _lock(root):
        saved = sealed_read(root / "predictions.json")
        cases, data, parent = _load(root, paths, base)
        if saved["decisions"] != parent or saved["records"].keys() != cases.keys():
            raise ValueError("Unverified predictions")
        results = {}
        for p in paths:
            n = p.name
            observed = {r["trajectory_id"]: r for r in release.packet(p)[1]}
            forecasts = saved["records"][n]
            if forecasts.keys() != observed.keys():
                raise ValueError("Incomplete panel")
            events = {}
            for i, r in observed.items():
                row = forecasts[i]
                k = row["fold"]
                if (
                    i not in cases[n][k]["omit"]
                    or row["request"] != content_hash(inputs(r))
                    or set(row["arms"]) != set(ARMS)
                ):
                    raise ValueError("Changed event")
                raw = sealed_read(
                    root / n / k / ("forecast-" + content_hash(i) + ".json")
                )
                if (
                    raw["plan"] != content_hash([parent, n, k, i, inputs(r)])
                    or {"fold": k, **raw["value"]} != row
                ):
                    raise ValueError("Changed forecast checkpoint")
                target = data[n][k]["target"]
                losses = {}
                for a, out in row["arms"].items():
                    if "error" in out:
                        losses[a] = None
                        continue
                    delta = (
                        np.subtract(
                            out["predicted"][target][1:], r["targets"][target][1:]
                        )
                        / data[n][k]["sd"]
                    )
                    loss = float(np.mean(delta**2))
                    if not np.isfinite(loss):
                        raise ValueError("Nonfinite loss")
                    losses[a] = loss
                events[i] = {"fold": k, "nmse": losses}
            results[n] = {"events": events, "summary": _describe(events)}
        return sealed_write(
            root / "scores.json",
            {"predictions": saved["artifact_sha256"], "cases": results},
        )


def _describe(events):
    result = {}
    for arm in ARMS:
        losses = [e["nmse"][arm] for e in events.values() if e["nmse"][arm] is not None]
        result[arm] = {
            "scored": len(losses),
            "expected": len(events),
            "mean": fmean(losses) if len(losses) == len(events) else None,
            "median_scored": median(losses) if losses else None,
            "worst_scored": max(losses, default=None),
        }
        for control in ("parent", "continued"):
            diffs = [
                e["nmse"][arm] - e["nmse"][control]
                for e in events.values()
                if e["nmse"][arm] is not None and e["nmse"][control] is not None
            ]
            result[arm][control] = {
                "paired": len(diffs),
                "wins": sum(d < 0 for d in diffs),
                "losses": sum(d > 0 for d in diffs),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "freeze", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("public", nargs="+", type=Path)
    args = parser.parse_args()
    if args.stage == "fit":
        value = train(args.root, args.public, args.workers, base=args.base)
    else:
        value = {"freeze": freeze, "score": score}[args.stage](
            args.root, args.public, base=args.base
        )
    print(args.stage, value["artifact_sha256"])
