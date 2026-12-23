"""Change one observed command at a time in a committed model.

Choose schedules using inputs alone. Varying auxiliary measurements cannot
stand in for command use. The crossed schedules have no reference outcomes.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_family.train import execute
from scripts.graph_release import locks, release
from scripts.protected_rehearsal import detached, predict

from . import assess


def nomination(schedules: list[dict], name: str) -> tuple[int, int] | None:
    """Largest RMS difference on equal clocks at a common command start."""
    pair, best = None, 0.0
    for i, j in combinations(range(len(schedules)), 2):
        a, b = schedules[i], schedules[j]
        u, v = a["inputs"][name], b["inputs"][name]
        if a["time"] != b["time"] or u[0] != v[0]:
            continue
        power = float(np.mean(np.subtract(u, v, dtype=float) ** 2))
        if not np.isfinite(power):
            raise ValueError("Invalid command")
        if power > best:
            pair, best = (i, j), power
    return pair


def substitute(a: dict, b: dict, name: str) -> dict:
    """Preserve the recipient's settings, initial values and other histories."""
    if any(
        set(d) != {"inputs", "auxiliaries", "initial", "time", "covariates"}
        for d in (a, b)
    ):
        raise ValueError("Use prediction requests only")
    left, right = a["inputs"][name], b["inputs"][name]
    if a["time"] != b["time"] or left[0] != right[0] or left == right:
        raise ValueError("Expected distinct schedules at a common start")
    return a | {"inputs": a["inputs"] | {name: right}}


def measure(base: dict, trial: dict, scales: dict) -> dict:
    """Compare size with the observed numerical discrepancy, without a fit decision."""
    if base["fallback"] or trial["fallback"]:
        return {"status": "numerical_fallback", "effects": {}, "grid_gap_sum": None}
    gap = None
    if base.get("gap") is not None and trial.get("gap") is not None:
        gap = base["gap"] + trial["gap"]
    effects = {}
    for y, sd in scales.items():
        a, b = base["predicted"][y], trial["predicted"][y]
        if not a or len(a) != len(b) or not sd > 0 or not np.isfinite(sd):
            raise ValueError("Invalid paired prediction")
        d = np.subtract(b, a, dtype=float)
        if d[0] != 0 or not np.isfinite(d).all():
            raise ValueError(
                "Command swap changed an initial value or invalidated an output"
            )
        j = int(np.argmax(np.abs(d)))
        effects[y] = {
            "signed": float(d[j]),
            "index": j,
            "max_sd": float(abs(d[j]) / sd),
            "rms_sd": float(np.mean((d / sd) ** 2) ** 0.5),
        }
    mx = max(r["max_sd"] for r in effects.values())
    status = (
        "identical"
        if mx == 0
        else "unassessed_resolution"
        if gap is None
        else "exceeds_grid_gap"
        if mx > gap
        else "within_grid_gap"
    )
    return {"status": status, "effects": effects, "grid_gap_sum": gap}


def audit(requests, ids, spec, scales, predict_one):
    """Try both contexts. A zero effect at these two settings is a local observation."""
    if len(ids) != len(requests) or len(set(ids)) != len(ids):
        raise ValueError("Incomplete schedule identifiers")
    cache = {}

    def issue(request):
        digest = content_hash(request)
        if digest not in cache:
            z = predict_one(request)
            if z["design"] != digest:
                raise ValueError("Command receipt mismatch")
            cache[digest] = z
        return cache[digest]

    records = []
    for c in spec["channels"]:
        if c["role"] != "external_inputs":
            continue
        name = c["name"]
        pair = nomination(requests, name)
        contexts = []
        if pair:
            for i, j in (pair, pair[::-1]):
                original = requests[i]
                trial = substitute(original, requests[j], name)
                data = measure(issue(original), issue(trial), scales)
                for effect in data["effects"].values():
                    effect["time"] = original["time"][effect["index"]]
                contexts.append({"base": ids[i], "donor": ids[j], **data})
        flags = {v["status"] for v in contexts}
        if not contexts:
            status = "no_compatible_pair"
        elif "exceeds_grid_gap" in flags:
            status = "exceeds_grid_gap"
        elif flags == {"identical"}:
            status = "identical"
        else:
            status = "indeterminate"
        records.append(
            {"name": name, "use": c["use"], "contexts": contexts, "status": status}
        )
    return records


def _run(folder, tag, selection, requests, ids, spec):
    model = predict.load(folder / tag, selection)
    return audit(
        requests, ids, spec, model[0]["scales"], lambda q: predict.one(*model, q)
    )


def _job(out, key, *args):
    return locks.stage(out, "probe", key, lambda: {"commands": _run(*args)})


def investigate(root: Path, workers: int = 1) -> dict:
    summary, cases = assess.read(root)
    out = root / "assessment" / "commands"
    folder = out.parent / "unpacked"
    with _lock(out):
        plan = locks.pin(
            out,
            {"study": summary["artifact_sha256"]},
            {
                "code": detached._digest(Path(__file__)),
                "replay": predict.implementation(),
            },
        )
        jobs = {}
        for k, q in cases.items():
            t, rows = release.packet(root / "compiled" / k)
            tag = q["public"]
            if content_hash([t, rows]) != tag:
                raise ValueError("Different schedules")
            jobs[k] = (
                out / tag,
                content_hash([plan, tag]),
                folder,
                tag,
                q["selection"],
                [inputs(r) for r in rows],
                [r["trajectory_id"] for r in rows],
                q["formal"],
            )
        entries = execute(_job, jobs, workers)
        items = {k: v["commands"] for k, v in entries.items()}
        values = [r for v in items.values() for r in v]
        counts = {
            u: dict(Counter(r["status"] for r in values if r["use"] == u))
            for u in sorted({r["use"] for r in values})
        }
        return sealed_write(
            out / "summary.json",
            locks.plain(
                {
                    "study": summary["artifact_sha256"],
                    "plan": plan,
                    "uses": counts,
                    "items": items,
                    "fallbacks": sum(
                        ctx["status"] == "numerical_fallback"
                        for r in values
                        for ctx in r["contexts"]
                    ),
                }
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    result = investigate(args.root, args.workers)
    print(result["uses"], "fallbacks", result["fallbacks"])
