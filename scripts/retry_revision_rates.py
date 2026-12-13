"""Distinguish exhausted budgets from incompatible local solutions on fitting rows."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.signal import lsim

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import assess_revision_feasibility as assessment
from scripts import run_revision_feasibility as pilot
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-revision-rate-retry-20261213")
SOURCE = "486590cf88b5d6e64b40cb16bb3275abce432e5d35b8971caa02b1d1f05ad131"
LIMIT = 6000


def response_columns(time, delta, rate, filter_rate):
    """Unit direct and filtered effects in a linear initialization surrogate."""
    if (
        time[0] != 0
        or len(time) < 3
        or time[1] <= 0
        or not np.allclose(np.diff(time), time[1])
        or rate <= 0
        or filter_rate <= 0
    ):
        raise ValueError("Expected positive rates and uniform times from zero")
    # z'=f(u-z), a'=u-ka, b'=z-kb. Input is linear between the supplied knots.
    system = (
        np.array([[-filter_rate, 0.0, 0.0], [0.0, -rate, 0.0], [1.0, 0.0, -rate]]),
        np.array([[filter_rate], [1.0], [0.0]]),
        np.eye(3)[1:],
        np.zeros((2, 1)),
    )
    return lsim(system, U=delta, T=time, interp=True)[1]


def alternate(obj, item, x):
    """Switch response timescale and seed both gains on matched training contrasts."""
    e = obj.engine
    r = pilot.coordinates.identify(obj)
    rev = e.spec["revision"]
    if (
        rev["form"] != "both"
        or len(r.gains) != 2
        or [e.keys[i] for i in r.gains] != rev["free"][1:]
    ):
        raise ValueError("Expected nested direct and filtered revision")
    dt = max(max(np.diff(row.time)) for row in e.rows)
    span = float(np.median([row.time[-1] - row.time[0] for row in e.rows]))
    slow = np.sqrt(dt * span)
    mid = np.sqrt(dt * slow)
    rate = 1 / dt if r.value(x) < 1 / mid else 1 / slow
    f = 1 / mid
    rows = {row.trajectory_id: row for row in e.rows}
    columns = []
    signals = []
    for pair in item["pairs"]:
        on, off = (rows[pair[k]] for k in ("on", "off"))
        delta = np.subtract(on.inputs[rev["driver"]], off.inputs[rev["driver"]])
        y = np.subtract(on.targets[rev["target"]], off.targets[rev["target"]])
        columns.append(response_columns(np.asarray(on.time), delta, rate, f))
        signals.append(y)
    gains, _, rank, _ = np.linalg.lstsq(
        np.vstack(columns), np.concatenate(signals), rcond=1e-10
    )
    if rank != 2 or not np.isfinite(gains).all():
        raise ValueError("Unresolved paired initialization")
    seed = x.copy()
    seed[r.index] = np.log(r.scale * rate)
    seed[list(r.gains)] = gains
    seed[e.keys.index(rev["free"][0])] = np.log(f)
    return seed


def actions(arm: dict, reviews: dict) -> list[list[str]]:
    """Keep a finished stronger branch. If the two agree, continue both in place."""
    x, y = (a["training_nmse"] for a in arm["attempts"])
    if max(x, y) <= 1.05 * min(x, y) + 1e-8:
        return [["continue"], ["continue"]]
    i = min(range(2), key=lambda j: reviews["branches"][j]["loss"])
    if not arm["attempts"][i]["terminal_matches"]:
        raise ValueError("Stronger branch still needs work")
    result = [["continue", "restart"], ["continue", "restart"]]
    result[i] = ["keep"]
    return result


def intake():
    cases, tasks, omitted = pilot.intake()
    root = pilot.ROOT
    source = sealed_read(root / "frozen.json")
    review = sealed_read(root / "assessment-plan.json")
    manifest = sealed_read(root / "search.json")
    if (
        source["artifact_sha256"] != SOURCE
        or source["plan"] != review["artifact_sha256"]
        or review["search"] != manifest["artifact_sha256"]
        or review["code"] != assessment.identity()
    ):
        raise ValueError("Different frozen pilot")
    subset = {}
    for key, (inputs, _, _) in cases.items():
        record = sealed_read(root / "fits" / f"{key}.json")
        if record["artifact_sha256"] != source["fits"][key]:
            raise ValueError("Different pilot fit")
        result = record["result"]
        decision = result["reviews"]["resolved"]
        if decision["both_responses_stable"]:
            continue
        arm = result["arms"]["resolved"]
        if not arm["passed"] or any(a["retained_stage"] != 1 for a in arm["attempts"]):
            raise ValueError("Missing retained continuation")
        shots = [
            assessment._verify(root, manifest, f"{key}-{i}-resolved") for i in (0, 1)
        ]
        subset[key] = (inputs, arm, actions(arm, decision), shots)
    return subset, tasks, omitted


def _retry(inputs, previous, action):
    obj = pilot.search.prepare(*inputs, pilot.search.SETTINGS["seed"])
    e = obj.engine
    x = e.vector(previous["parameters"])
    seed = alternate(obj, inputs[1], x) if action == "restart" else x
    model = pilot.fitting.Projected(obj)
    trial = model.solve(seed, "resolved", LIMIT)
    return trial | {
        "initial": previous["parameters"],
        "seed": seed.tolist(),
        "bound": model.rate.maximum,
        "rollouts_per_call": len(model.records),
        "readout": model.readout.stats,
    }


def _worker(args):
    dest, digest, name, inputs, previous, action = args
    return checkpoint(
        dest,
        name,
        content_hash([digest, name]),
        partial(_retry, inputs, previous, action),
    )


def _assess(case, trials):
    inputs, baseline, choices, previous = case
    obj = pilot.search.prepare(*inputs, pilot.search.SETTINGS["seed"])
    arms = {"prior": baseline}
    reviews = {}
    for policy in sorted(set().union(*choices) - {"keep"}):
        shots = [
            previous[i] if options == ["keep"] else trials[(i, policy)]
            for i, options in enumerate(choices)
        ]
        arms[policy], reviews[policy] = assessment.evaluate(
            inputs, obj, baseline, shots
        )
    return {
        "fit_ids": [r["trajectory_id"] for r in inputs[2]],
        "arms": arms,
        "reviews": reviews,
        "actions": choices,
        "selected": assessment.select(arms, reviews),
        "extra_calls": sum(s["calls"] for s in trials.values()),
        "trials": {f"{i}-{name}": content_hash(s) for (i, name), s in trials.items()},
    }


def identity():
    return assessment.identity() | {
        Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    }


def run(root: Path, workers: int):
    if not 1 <= workers <= 12:
        raise ValueError("Expected 1 to 12 workers")
    with _lock(root):
        cases, tasks, omitted = intake()
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "training-rate-retry-1",
                "source": SOURCE,
                "code": identity(),
                "limit": LIMIT,
                "omitted": omitted,
                "actions": {k: v[2] for k, v in cases.items()},
            },
        )
        digest = plan["artifact_sha256"]
        trials = {key: {} for key in cases}
        ids = [
            (key, i, name)
            for key, case in cases.items()
            for i, options in enumerate(case[2])
            for name in options
            if name != "keep"
        ]
        queue = [
            (
                root / "runs",
                digest,
                f"{key}-{i}-{name}",
                cases[key][0],
                cases[key][3][i],
                name,
            )
            for key, i, name in ids
        ]
        if (root / "frozen.json").exists() and (
            any(not (dest / f"{name}.json").exists() for dest, _, name, *_ in queue)
            or any(not (root / "fits" / f"{k}.json").exists() for k in cases)
        ):
            raise ValueError("Lost sealed result")
        with ProcessPoolExecutor(workers) as pool:
            for (key, i, name), value in zip(
                ids, pool.map(_worker, queue), strict=True
            ):
                trials[key][i, name] = value
        fits = {}
        for key, case in cases.items():
            saved = checkpoint(
                root / "fits",
                key,
                content_hash([digest, key]),
                partial(_assess, case, trials[key]),
            )
            if saved["trials"] != {
                f"{i}-{n}": content_hash(v) for (i, n), v in trials[key].items()
            }:
                raise ValueError("Different trial evidence")
            fits[key] = sealed_read(root / "fits" / f"{key}.json")["artifact_sha256"]
        if plan["code"] != identity():
            raise ValueError("Changed retry source")
        frozen = sealed_write(root / "frozen.json", {"plan": digest, "fits": fits})
        jobs = {k: v[0] for k, v in cases.items()}
        return pilot.study.prior._assess(
            root, plan, jobs, tasks, dict.fromkeys(jobs), frozen
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
