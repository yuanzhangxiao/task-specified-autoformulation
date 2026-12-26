"""Run or verify a fixed full-training ablation with one or two CPU workers."""

from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.feedback_paths import graph, integrate, issue, trials
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import ledger, recovery
from .ledger import Assignment

PROTOCOL = ids.PROJECT / "docs/PHASE_C_JOINT_FITTING_PLAN.md"


def method() -> dict:
    """Exclude other ongoing studies and their repository state from this pin."""
    sources = Path(__file__).parent
    return {
        "design": ids.sha(PROTOCOL),
        "upstream": trials.protocol(),
        "history": ledger.HISTORY,
        "files": {
            n: ids.sha(sources / n)
            for n in (
                "__init__.py",
                "objective.py",
                "recovery.py",
                "ledger.py",
                "run.py",
            )
        },
        "readers": {m.__name__: ids.sha(Path(m.__file__)) for m in (ids, issue, locks)},
    }


def _validate(base: dict, result: dict, diagnostic: dict) -> None:
    """Reconstruct the charge and exact winner, including unsuccessful slots."""
    work = recovery.ZERO.copy()
    work["audits"] = 2 if "theta" in base else 0
    if diagnostic["recheck"] != work["audits"]:
        raise ValueError("Missing baseline replay")
    origin, best = "base", base
    for route in ("continue", "restart"):
        log = diagnostic[route]
        limits = {"full": recovery.LIMIT - recovery.RETRACT, "repair": recovery.RETRACT}
        if route == "restart":
            limits["window"] = recovery.WINDOW
            limits["full"] -= recovery.WINDOW
        ids.exact(log["stages"], set(limits))
        for name, stage in log["stages"].items():
            if (
                stage["limit"] != limits[name]
                or not 0 <= stage["unstable"] <= stage["calls"] <= limits[name]
                or (stage["calls"] == 0 and name != "repair")
            ):
                raise ValueError("Invalid stage cost")
            work["local" if name == "window" else "rollout"] += stage["calls"]
            work["unstable"] += stage["unstable"]
        if len(log["candidates"]) > recovery.CANDIDATES:
            raise ValueError("Too many endpoint checks")
        for i, item in enumerate(log["candidates"]):
            work["audits"] += 2
            if recovery._better(item["fit"], best):
                best, origin = item["fit"], f"{route}/{i}"
    cumulative = {k: n + base["work"][k] for k, n in work.items()}
    if (
        work != diagnostic["added"]
        or origin != diagnostic["from"]
        or best | {"work": cumulative} != result
    ):
        raise ValueError("Stored work or winning endpoint changed")


def _physical(
    root: Path, plan: str, task: Assignment, name: str, verify: bool
) -> tuple[dict, dict]:
    """Serialize computation separately from timings and nomination provenance."""
    token = task.physical(name)
    base = task.records[name]
    option = base["option"]
    model = graph.restore(task.brief, option["model"])
    path = root / "physical" / f"{token}.json"
    usage = root / "usage" / f"{token}.json"
    if path.is_symlink() or usage.is_symlink():
        raise ValueError("Unexpected link in recovery cache")
    if path.exists():
        record = sealed_read(path)
    else:
        if verify:
            raise ValueError("Missing recovery checkpoint during verification")
        start, cpu = time.monotonic(), time.process_time()
        result, diagnostic = recovery.detailed(
            task.brief, task.data, model, option["start"], base["result"]
        )
        elapsed = {
            "seconds": time.monotonic() - start,
            "cpu": time.process_time() - cpu,
        }
        payload = locks.plain(
            {
                "physical": token,
                "plan": plan,
                "result": result,
                "diagnostic": diagnostic,
            }
        )
        record = ids.write(path, payload)
        ids.write(usage, {"receipt": record[ids.DIGEST], **elapsed})
    if record["plan"] != plan or record["physical"] != token:
        raise ValueError("Different recovery plan or inputs")
    if usage.exists() and sealed_read(usage)["receipt"] != record[ids.DIGEST]:
        raise ValueError("Incorrect cost attribution")
    _validate(base["result"], record["result"], record["diagnostic"])
    audits = {"base": 0, "returned": 0}
    if verify:
        field = integrate.Field.build(task.brief, model)
        for label, result in [("base", base["result"]), ("returned", record["result"])]:
            audits[label] = recovery.verify(task.brief, task.data, field, result)
    return record, audits


def _chunk(item: tuple) -> dict:
    root, plan, task, names, verify = item
    records = {}
    for name in names:
        rec, audit = _physical(root, plan, task, name, verify)
        records[rec["physical"]] = {"pin": rec[ids.DIGEST], "check": audit}
    print("Verified" if verify else "Recovered", len(names), task.key, flush=True)
    return records


def _emit(
    root: Path,
    task: Assignment,
    name: str,
    source: dict,
    verify: bool,
) -> str:
    token = task.physical(name)
    saved = ids.read(root / "physical" / f"{token}.json", source[token]["pin"])
    payload = {
        **{k: v for k, v in saved.items() if k != ids.DIGEST},
        "key": task.key,
        "slot": name,
        "base": task.records[name][ids.DIGEST],
        "receipt": saved[ids.DIGEST],
    }
    dest = root / task.key / f"{name}.json"
    if verify:
        return ids.read(dest, ids.content_hash(payload))[ids.DIGEST]
    return ids.write(dest, payload)[ids.DIGEST]


def collect(
    tasks: list[Assignment],
    root: Path,
    pin: str | None,
    workers: int = 1,
    verify: bool = False,
) -> str:
    """Seal invitations before computing. Resume only exact physical matches."""
    if workers not in (1, 2) or not tasks or len({t.key for t in tasks}) != len(tasks):
        raise ValueError("Need one or two workers and a distinct nonempty roster")
    for t in tasks:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+/full", t.key) or not t.records:
            raise ValueError("Need safe full-training task keys")
        if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", n) for n in t.records):
            raise ValueError("Unsafe slot")
        assigned = [name for roster in t.rosters.values() for name in roster]
        if set(assigned) != t.records.keys() or len(assigned) != len(t.records):
            raise ValueError("Unmatched invitation")
    prefix = "both" if pin else "history"
    manifest = root / ("manifest.json" if pin else "history.json")
    if verify and not manifest.exists():
        raise ValueError("No sealed panel to verify")

    def bind(path: Path, payload: dict) -> str:
        if verify:
            return ids.read(path, ids.content_hash(payload))[ids.DIGEST]
        return ids.write(path, payload)[ids.DIGEST]

    with _lock(root):
        spec = method()
        plan = bind(root / "method.json", spec)
        asked = {
            "plan": plan,
            "joint": pin,
            "tasks": {
                task.key: {
                    "data": task.binding,
                    "rosters": task.rosters,
                    "slots": {
                        name: [r[ids.DIGEST], task.physical(name)]
                        for name, r in task.records.items()
                    },
                }
                for task in tasks
            },
        }
        invitations = bind(root / f"{prefix}-invitations.json", asked)
        seen, chunks = set(), []
        for task in tasks:
            fresh = []
            for name in task.records:
                token = task.physical(name)
                if token not in seen:
                    fresh.append(name)
                    seen.add(token)
            for i in range(0, len(fresh), 4):
                chunks.append((root, plan, task, fresh[i : i + 4], verify))
        if workers == 1:
            runs = list(map(_chunk, chunks))
        else:
            with ProcessPoolExecutor(workers) as pool:
                runs = list(pool.map(_chunk, chunks))
        if method() != spec:
            raise ValueError("Implementation changed during the run")
        physical = {k: v for block in runs for k, v in block.items()}
        if set(physical) != seen:
            raise ValueError("Incomplete physical receipts")
        outputs = {
            t.key: {n: _emit(root, t, n, physical, verify) for n in t.records}
            for t in tasks
        }
        payload = {
            "plan": plan,
            "invitations": invitations,
            "history": ledger.HISTORY,
            "joint": pin,
            "tasks": outputs,
            "physical": {k: v["pin"] for k, v in physical.items()},
        }
        if verify:
            final = ids.read(manifest, ids.content_hash(payload))
            ids.write(
                root / f"{prefix}-verified.json",
                {
                    "manifest": final[ids.DIGEST],
                    "audits": {k: v["check"] for k, v in physical.items()},
                },
            )
        else:
            final = ids.write(manifest, payload)
        return final[ids.DIGEST]


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--joint", type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    tasks = ledger.load(
        trials.Study(args.pilot, args.replay, args.original), args.joint, args.pin
    )
    print(collect(tasks, args.destination, args.pin, args.workers, args.verify))


if __name__ == "__main__":
    cli()
