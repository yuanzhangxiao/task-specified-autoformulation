"""Matched elapsed and CPU measurements on prior fixed graph search controls.

Clocks never enter model choice. Reopening an output directory returns the
original measurements. Use another directory to replicate on a new machine.
"""

from __future__ import annotations

import argparse
import platform
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash

from . import locks, minimax
from . import search_study as graph
from . import separation_study as gain

TRIALS = 3
METRICS = ("wall", "cpu")


def _clock(f, *args, **kwargs):
    start = perf_counter_ns()
    cpu = process_time_ns()
    result = f(*args, **kwargs)
    spent = process_time_ns() - cpu
    elapsed = perf_counter_ns() - start
    return result, {"wall": elapsed, "cpu": spent}


def _graphs(i: int, reverse: bool, expected: dict) -> dict:
    p = graph.random_problem(i)
    policy = graph.PROTOCOL
    options = ("brute", "packed")
    times = {}
    for mode in options[::-1] if reverse else options:
        if mode == "brute":
            data, times[mode] = _clock(graph._brute, p, policy["budget"])
            best = data.pop("best")
            if data != expected["brute"]:
                raise ArithmeticError("Different enumeration work")
        else:
            run, times[mode] = _clock(
                graph.search,
                p,
                keep=policy["keep"],
                budget=policy["budget"],
                accept=graph._accept,
                packing=True,
                nodes=2 ** len(p.edits) + 1,
            )
            best = run.solutions
            if not run.exact or run.work != expected["methods"]["packed"]:
                raise ArithmeticError("Different search work")
        if locks.plain([asdict(s) for s in best]) != expected["best"]:
            raise ArithmeticError("Different ordered solutions")
    return times


def _gains(key: str, i: int, reverse: bool, expected: dict) -> dict:
    p, d = gain.generate(key, i)
    options = ("unpruned", "proofs")
    times = {}
    for mode in options[::-1] if reverse else options:
        result, times[mode] = _clock(
            minimax.solve,
            p,
            d,
            max_terms=3,
            limit=7,
            nodes=5000,
            attempts=300,
            learn=mode == "proofs",
        )
        models, r = result
        if any(
            not p.eligible(p.graph(s)) or not d.valid(s, b) for s, b in models.items()
        ):
            raise ArithmeticError("Failed gain replay")
        if expected[mode] != {
            "status": r["status"],
            "cost": r["upper"],
            "fits": r["work"]["fits"],
            "expanded": r["work"]["expanded"],
            "cuts": len(r["cuts"]),
            "unknown": r["unknown_supports"],
        }:
            raise ArithmeticError("Different numerical search decisions")
    return times


def _record(key, i, trial, source):
    value = source["value"]
    reverse = (trial + i) % 2 == 1
    if key == "graph":
        return _graphs(i, reverse, value)
    return _gains(key, i, reverse, value)


def aggregate(runs: list[list[dict]]) -> dict:
    """Median of per-pass totals in seconds. Preserve the raw pass totals."""
    if not runs or not runs[0] or any(len(x) != len(runs[0]) for x in runs):
        raise ValueError("Unmatched timing panel")
    out = {}
    for method in sorted(runs[0][0]):
        out[method] = {}
        for measure in METRICS:
            totals = [
                sum(row[method][measure] for row in trial) / 1e9 for trial in runs
            ]
            out[method][measure] = {"seconds": totals, "median": median(totals)}
    return out


def _program():
    return {
        "graph": locks.revision(
            "search_study", "topology", "search", "evidence", "contrasts"
        ),
        "numerical": gain._code(),
        "clock": locks.revision("timing"),
    }


def _reference(archive: Path, code: dict) -> dict:
    cases = {}
    for tag, folder in (("graph", "search-study"), ("numerical", "separation")):
        path = archive / folder
        plan = sealed_read(path / "plan.json")
        expected = plan["artifact_sha256"]
        if (
            plan["code"] != code[tag]
            or sealed_read(path / "summary.json")["plan"] != expected
        ):
            raise ValueError("Changed controls")
        config = plan["config"]
        if tag == "graph":
            if config != graph.PROTOCOL:
                raise ValueError("Changed graph settings")
            cases["graph"] = [
                sealed_read(path / f"small-{i:03}.json") for i in range(config["small"])
            ]
            if any(d["plan"] != expected for d in cases["graph"]):
                raise ValueError("Mismatched enumeration")
        else:
            if config != {"replicates": 20, "seed": gain.SEED}:
                raise ValueError("Changed numerical settings")
            for key in gain.REGIMES:
                rows = [
                    sealed_read(path / key / str(i) / "result.json")
                    for i in range(config["replicates"])
                ]
                if any(
                    row["plan"] != content_hash([expected, key, i])
                    for i, row in enumerate(rows)
                ):
                    raise ValueError("Mismatched numerical controls")
                cases[key] = rows
    return cases


def run(root: Path, archive: Path):
    code = _program()
    cases = _reference(archive, code)
    with _lock(root):
        plan = locks.pin(
            root,
            {
                "cases": content_hash(cases),
                "passes": TRIALS,
                "machine": platform.machine(),
                "system": platform.system(),
            },
            code,
        )
        output = {}
        for key, records in cases.items():
            group = []
            for trial in range(TRIALS):
                rows = []
                warm = False
                for i, s in enumerate(records):
                    label = f"{key}-{trial}-{i:02}"
                    if not warm and not (root / (label + ".json")).exists():
                        _record(key, i, trial, s)
                        warm = True
                    parent = content_hash([plan, key, i, trial])

                    def timed(k=key, j=i, t=trial, record=s):
                        return _record(k, j, t, record)

                    rows.append(locks.stage(root, label, parent, timed))
                group.append(rows)
                print(key, trial + 1, flush=True)
            output[key] = aggregate(group)
        if code != _program():
            raise ValueError("Changed timing implementation")
        return sealed_write(root / "summary.json", {"plan": plan, "seconds": output})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--archive", type=Path, required=True)
    a = cli.parse_args()
    print(run(a.root, a.archive)["artifact_sha256"])
