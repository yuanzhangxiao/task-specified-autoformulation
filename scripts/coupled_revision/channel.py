"""Post-selection sensitivity to one supplied schedule at fixed auxiliary histories.

A mixed schedule is a query to the selected model. It is never a new observation,
a refitting target, an estimate of a physical causal effect or a promotion rule.
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import audit, numeric, protocol, records, review, system


def path_to(dependencies: dict, source: str, target: str) -> list[str]:
    """Report one shortest declared dependency path, irrespective of gain."""
    seen = {target}
    queue = deque([[target]])
    while queue:
        path = queue.popleft()
        if path[0] == source:
            return path
        for parent in sorted(dependencies.get(path[0], [])):
            if parent not in seen:
                queue.append([parent, *path])
                seen.add(parent)
    return []


def cross(off: dict, on: dict, pair: dict) -> tuple[dict, dict]:
    """Cross a single changed input with the two supplied auxiliary histories."""
    driver = pair["driver"]
    for row in (off, on):
        if set(row) != {"inputs", "auxiliaries", "time", "initial", "covariates"}:
            raise ValueError("Expected an input-only request")
    for field in ("initial", "time", "covariates"):
        if off[field] != on[field]:
            raise ValueError("Mismatched paired starts or dates")
    for field in ("inputs", "auxiliaries"):
        if off[field].keys() != on[field].keys():
            raise ValueError("Mismatched supplied channels")
        for name, x in off[field].items():
            y = on[field][name]
            if not x or len(x) != len(y) or len(x) != len(off["time"]) or x[0] != y[0]:
                raise ValueError("Unequal initial inputs or lengths")
    changed = [k for k in off["inputs"] if off["inputs"][k] != on["inputs"][k]]
    if changed != [driver]:
        raise ValueError("One changed input is required")
    i = next(
        i for i, a in enumerate(off["inputs"][driver]) if a != on["inputs"][driver][i]
    )
    if (
        i != pair["start"]
        or sorted(
            k
            for k in off["auxiliaries"]
            if off["auxiliaries"][k] != on["auxiliaries"][k]
        )
        != pair["changed_auxiliaries"]
    ):
        raise ValueError("Pair metadata does not match inputs")
    return off | {"inputs": on["inputs"]}, on | {"inputs": off["inputs"]}


def decompose(y00, y10, y01, y11, pair: dict, time: list) -> dict:
    """At each fixed auxiliary history subtract forecasts with the two inputs.

    The first index denotes driver schedule, the second all the auxiliaries.
    Keep both orders so that an interaction is not silently assigned to one.
    """
    y = np.asarray((y00, y10, y01, y11), float)
    if y.shape != (4, len(time)) or not np.isfinite(y).all():
        raise ValueError("Invalid mixed forecasts")
    k = time.index(pair["peak_time"])
    start = pair["start"]
    if not 0 <= start <= k:
        raise ValueError("Extremum outside intervention")
    total = y[3] - y[0]
    if not np.isclose(total[k], pair["predicted"], atol=1e-9, rtol=1e-9):
        raise ValueError("Peak differs from archived pair")
    at_off, at_on = y[1] - y[0], y[3] - y[2]

    def rms(x):
        return float(np.sqrt(np.mean(np.square(x[start:]))))

    return {
        "total": float(total[k]),
        "driver_at_off": float(at_off[k]),
        "driver_at_on": float(at_on[k]),
        "aux_at_off": float(y[2, k] - y[0, k]),
        "aux_at_on": float(y[3, k] - y[1, k]),
        "interaction": float(at_on[k] - at_off[k]),
        "total_rms": rms(total),
        "driver_at_off_rms": rms(at_off),
        "driver_at_on_rms": rms(at_on),
    }


def _simulate(row, model, requests):
    """Assess artificial schedules at two resolutions, isolating failures."""
    team = system.System.load(row["record"], requests)
    grid = row["parent"]["grid"]
    try:
        coarse = numeric.replay(team, model, grid["check"])
        fine = numeric.replay(team, model, grid["fine"])
        errors = set()
        for trajectory in (coarse, fine):
            errors.update(review.domains(row["record"], team, model, trajectory))
        scales = np.array([row["scales"][name] for name in team.law.targets])
        if np.max(abs(fine.y - coarse.y) / scales) > 1e-5:
            errors.add("grid_unresolved")
        if not errors:
            return [(v, []) for v in review.split(requests, team.law.targets, fine.y)]
    except (ArithmeticError, np.linalg.LinAlgError):
        errors = {"nonfinite"}
    if len(requests) == 1:
        return [(None, sorted(errors))]
    half = len(requests) // 2
    return _simulate(row, model, requests[:half]) + _simulate(
        row, model, requests[half:]
    )


def _mixed(row, model, requests):
    size = 8
    return [
        forecast
        for start in range(0, len(requests), size)
        for forecast in _simulate(row, model, requests[start : start + size])
    ]


def measure(row):
    """Use all eligible comparison pairs. Deduplicate identical model requests."""
    if not row["training_only"]:
        raise ValueError("Only training observations are allowed")
    cases = {
        c["id"]: (req, c["forecast"])
        for c, req in zip(row["curves"], row["requests"], strict=True)
    }
    if len(cases) != len(row["curves"]):
        raise ValueError("Nonunique events")
    choices = {"parent": row["parent"]["base"], **row["arms"]}
    checks = {
        k: v["review"]["report"]["contrasts"]["pairs"] for k, v in choices.items()
    }
    catalog = {}
    mixes = []
    result = []
    fields = ("off", "on", "driver", "target", "peak_time", "observed", "mandatory")
    for group in zip(*checks.values(), strict=True):
        base = group[0]
        if any(any(p[f] != base[f] for f in fields) for p in group):
            raise ValueError("Differences across comparison designs")
        off, on = (cases[base[k]][0] for k in ("off", "on"))
        a, b = cross(off, on, base)
        if base["changed_auxiliaries"]:
            keys = content_hash(a), content_hash(b)
            catalog[keys[0]], catalog[keys[1]] = a, b
            mixes.append(keys)
        else:
            mixes.append(None)
        result.append(
            {
                **{f: base[f] for f in fields},
                "path": path_to(
                    row["record"]["dependencies"], base["driver"], base["target"]
                ),
                "by_arm": {},
            }
        )
    cache = {}
    for arm, choice in choices.items():
        model = choice["model"]
        digest = content_hash(model)
        if digest not in cache:
            raw = _mixed(row, model, list(catalog.values()))
            cache[digest] = dict(zip(catalog, raw, strict=True))
        for i, pair in enumerate(checks[arm]):
            t = pair["target"]
            off, on = (cases[pair[k]] for k in ("off", "on"))
            y00, y11 = off[1][arm][t], on[1][arm][t]
            if mixes[i]:
                (a, e), (b, f) = (cache[digest][v] for v in mixes[i])
                if e or f:
                    result[i]["by_arm"][arm] = {"unresolved": sorted(set(e + f))}
                    continue
                y10, y01 = a[t], b[t]
            else:
                y10, y01 = y11, y00
            result[i]["by_arm"][arm] = decompose(
                y00, y10, y01, y11, pair, off[0]["time"]
            )
    return {"pairs": result, "mixed_schedules": len(catalog), "distinct": len(cache)}


def _task(args):
    out, pin, row = args
    dest, key = protocol.assignment(out, pin, row["ref"])
    with _lock(dest):
        values = locks.stage(dest, "response", key, lambda: measure(row))
    return row["case"], values


def run(root: Path, workers: int):
    out = root / "channel"
    with _lock(out):
        config = {"audit": sealed_read(root / "audit/results.json")["artifact_sha256"]}
        code = records.sources("channel")
        stamp = locks.pin(out, config, code)
        tasks = [(out, stamp, row) for row in audit.load(root / "audit")]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            values = dict(pool.map(_task, tasks))
        records.same(code, records.sources("channel"), "Changed sensitivity code")
        data = sealed_write(
            out / "results.json",
            {"plan": stamp, **config, "cases": values, "post_selection": True},
        )
        pairs = [p for v in values.values() for p in v["pairs"]]
        return {
            "sha256": data["artifact_sha256"],
            "cases": len(values),
            "pairs": len(pairs),
            "mixed_schedules": sum(v["mixed_schedules"] for v in values.values()),
            "unresolved": sum(
                "unresolved" in x for p in pairs for x in p["by_arm"].values()
            ),
        }


def read(root: Path, audit_hash: str):
    data = sealed_read(root / "channel/results.json")
    plan = sealed_read(root / "channel/plan.json")
    records.same(
        [data["audit"], data["plan"], plan["code"], plan["config"]],
        [
            audit_hash,
            plan["artifact_sha256"],
            records.sources("channel"),
            {"audit": audit_hash},
        ],
        "Changed post-selection diagnostic",
    )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.workers), indent=2))
