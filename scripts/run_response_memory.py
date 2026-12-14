"""Challenge persistent training discrepancies with a single new lag or no change."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import response_memory as memory
from autoformalism.staged_topology import content_hash
from scripts import assess_multifeature_refit as assess
from scripts import run_multifeature_refit as pilot
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-response-memory-20261214")
SOURCE = "d273fe8e8f133a252548d02d45ed31e35847982418bdb1dbc9936957d7eb205b"
STARTS = {"retained": 10.0, "slower": 80.0}
MODES = ("shape", "gap")
CONTROL = "unchanged"


def nominate(item: dict, evidence: dict) -> list[str]:
    """Try every existing endogenous drive, only after a replicated sign mismatch."""
    request = evidence.get("proposal_request") or {}
    if (
        evidence.get("action") != "retain_original"
        or request.get("action") != "request_alternative_hypothesis"
        or request.get("target") != item["target"]
        or item["target"] != "I"
        or request.get("scope") != "localized_training_discrepancy"
    ):
        return []
    pairs = evidence["verified_pairs"]
    if not {"parent-shape", "parent-gap"} <= {p["source"] for p in pairs}:
        return []
    for p in pairs:
        if (
            not p["persistent_early"]
            or p["event"] != request["event"]
            or not p["observed_changes"][0] > 0
            or len(p["predicted_changes"]) != 2
            or not all(v[0] < 0 for v in p["predicted_changes"])
        ):
            return []
    spec = item["spec"]
    terms = spec["evidence"]["screen_by_target"]["I"]["terms"]
    names = sorted(n for n in terms if not n.endswith("^2"))
    if (
        not set(names) <= set(memory.SOURCES)
        or not names
        or len(set(names)) != len(names)
        or not set(names)
        <= set(spec["graph"]["sources"]["I"]) - {item["driver"], "I", CONTROL}
    ):
        raise ValueError("Inconsistent drive inventory")
    return [CONTROL, *names]


def intake():
    """Pin the earlier hypothesis requests and the exact twelve training rows."""
    upstream = sealed_read(pilot.ROOT / "assessment" / "summary.json")
    if upstream["artifact_sha256"] != SOURCE:
        raise ValueError("Changed upstream evidence")
    cases = {}
    for label, (case, starts) in pilot.intake().items():
        name, role = label.rsplit("-", 1)
        if role != "parent":
            continue
        (_, item, rows), prior = case
        if (
            set(starts) != STARTS.keys()
            or prior["fit_ids"] != [r["trajectory_id"] for r in rows]
            or not all(k.startswith("train_") for k in prior["fit_ids"])
        ):
            raise ValueError("Changed fitting rows or starts")
        for source in nominate(item, upstream["feedback"][name]):
            cases[name, source] = case, starts
    if not cases:
        raise ValueError("No qualified requests")
    return cases


def problem(case, source: str, minutes: float):
    """Use the previous safeguards including headroom for the input contrast."""
    candidate = case if source == CONTROL else memory.child(case, source, minutes)
    inputs, prior = candidate
    search = pilot.original.source.runner.search
    obj = search.prepare(*inputs, search.SETTINGS["seed"])
    obj.engine.set_resolution(prior["fit"]["rk4_substeps"])
    model = assess._Interior(obj, prior["fit"]["parameters"], "shape")
    pilot.recovery._roundoff(model)
    if source != CONTROL:
        memory.bound(model)
    return model


def nested(model, parent: list) -> float:
    """Check all zero-gain forecasts against the finer parent replay."""
    delta = 0.0
    engine = model.e
    params = dict(zip(engine.keys, model.origin.tolist(), strict=True))
    report = engine.replay({"parameters": params})
    if report is None:
        raise ValueError("Unresolved nested start")
    for a, b in zip(parent, report[1]["curves"], strict=True):
        if a["trajectory_id"] != b["trajectory_id"] or a["time"] != b["time"]:
            raise ValueError("Changed event order")
        for key in engine.names:
            diff = np.subtract(a["predicted"][key], b["predicted"][key])
            delta = max(delta, float(np.max(abs(diff))))
    if not np.isfinite(delta) or delta > 1e-8:
        raise ValueError("Child at zero gain differs from parent")
    return delta


def _solve(root, plan, name, source, case, start, params, reference):
    label = f"{name}-{source}-{start}"
    minutes = STARTS[start]
    model = problem(case, source, minutes)
    initial = params if source == CONTROL else memory.extend(params, minutes)
    difference = nested(model, reference)
    screen = checkpoint(
        root / "screen", label, content_hash([plan, label]), model.screen
    )
    # At zero new gain, the rate has exactly zero prediction sensitivity.
    # Keep its native log coordinate instead of amplifying this flat column.
    if source != CONTROL:
        rate = screen["columns"][memory.RATE]
        if rate["prediction_rms"] > 1e-10:
            raise ValueError("Unexpected effect of a disconnected lag")
        screen = screen | {
            "columns": {k: v for k, v in screen["columns"].items() if k != memory.RATE}
        }
    pilot.recovery.rescale(model, screen)
    results = {}
    for mode in MODES:
        model.gap = mode == "gap"
        trial = f"{label}-{mode}"
        first = checkpoint(
            root / "first",
            trial,
            content_hash([plan, trial, initial]),
            partial(pilot._stage, model, initial),
        )
        best = first
        if not first["success"] or first["terminal"] != first["parameters"]:
            restart = first["parameters"] or first["terminal"]
            if restart is not None:
                second = checkpoint(
                    root / "continued",
                    trial,
                    content_hash([plan, trial, first]),
                    partial(pilot._stage, model, restart),
                )
                if second["parameters"] is not None and (
                    first["parameters"] is None
                    or second["feature_mse"] <= first["feature_mse"] + 1e-8
                ):
                    best = second
                best = best | {k: first[k] + second[k] for k in ("calls", "jacobians")}
        results[mode] = best
        print(trial, best["stop"], best["feature_mse"], flush=True)
    return {"max_parent_difference": difference, "start": initial, "trials": results}


def _job(args):
    root, plan, name, source, _, start, _, _ = args
    label = f"{name}-{source}-{start}"
    return label, checkpoint(
        root / "runs", label, content_hash([plan, label]), partial(_solve, *args)
    )


def identity():
    files = [
        Path(m.__file__)
        for m in (memory, assess, assess.retry, assess.old, assess.audit)
    ]
    return pilot.identity() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), *files]
    }


def run(root: Path, workers: int):
    if not 1 <= workers <= 8:
        raise ValueError("Expected 1 to 8 workers")
    with _lock(root):
        cases = intake()
        plan = sealed_write(
            root / "plan.json",
            {
                "source": SOURCE,
                "code": identity(),
                "protocol": "response-memory-1",
                "cases": {f"{n}-{s}": content_hash(v) for (n, s), v in cases.items()},
                "minutes": STARTS,
                "modes": list(MODES),
                "limit": pilot.LIMIT,
                "max_stages": 2,
            },
        )
        references = {}
        tasks = []
        for (name, source), (case, starts) in cases.items():
            if name not in references:
                p = case[1]["fit"]["parameters"]
                references[name] = list(assess.previous._curves(case, p).values())
            for start, params in starts.items():
                tasks.append(
                    (
                        root,
                        plan["artifact_sha256"],
                        name,
                        source,
                        case,
                        start,
                        params,
                        references[name],
                    )
                )
        with ProcessPoolExecutor(workers) as pool:
            records = dict(pool.map(_job, tasks))
        if identity() != plan["code"]:
            raise ValueError("Source changed during run")
        return sealed_write(
            root / "results.json", {"plan": plan["artifact_sha256"], "runs": records}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
