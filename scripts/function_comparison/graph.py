"""Run each static fit in a fresh process, counting imports through model export."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.discovery_llm import protocol as p
from scripts.discovery_llm import runner
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import inputs

from . import batch, plans

BUDGET = 1500
BLAS = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _name(label: str):
    pieces = label.split("/")
    if len(pieces) != 3 or not re.fullmatch(r"packet_[a-f0-9]{16}", pieces[0]):
        raise ValueError("Malformed training label")
    name, model, index = pieces
    if not re.fullmatch(r"s[0-9]+", index):
        raise ValueError("Bad repetition")
    return name, p.profile(model, int(index[1:]))


def source(root: Path, label: str, bundle: str) -> dict:
    """Validate the independently transferred worker journal, including attempts."""
    folder = root / "transfers/initial"
    table = p.load(folder / "bundle.json", bundle)
    sha = table["roster"][label]
    path = folder / "jobs" / (sha + ".json")
    job = p.load(path, sha)
    if job["profile"] != _name(label)[1] or job["turn"] != 0:
        raise ValueError("Wrong graph collection profile")
    out = batch.receive(path, sha)
    return {
        "protocol": table["protocol"],
        "batch": sha,
        "replies": out[p.SEAL],
        "timing": out["timing"],
    }


def common(run: dict) -> bool:
    """No new prefix selection if the complete model exceeds the common budget."""
    return not run["interrupted"] and (
        run["process_cpu_ns"] + run["provider_client_cpu_ns"] <= 10**9 * BUDGET
    )


def _piece(history: Path, root: Path, label: str, bundle: str, *, verify: bool):
    """Exactly one fit, or read-only reverse-order replay. No network."""
    name, profile = _name(label)
    origin = source(root, label, bundle)
    enrolled = ids.read(root / "enrollment.json", origin["protocol"])
    packet, request = plans.files(history, name)
    if (
        inputs.fingerprint(packet, request) != enrolled["entries"][name]["inputs"]
        or origin["timing"]["plan"] != origin["batch"]
    ):
        raise ValueError("Unexpected training inputs")
    record = {
        "code": p.sha(Path(__file__)),
        "key": label,
        "bundle": bundle,
        "inputs": origin,
    }
    home = root / "static" / label
    dest = home / "run"
    clock = home / "clock.json"
    done = home / "done.json"
    with _lock(home):
        already = (home / "reserved.json").exists()
        if verify and (not clock.is_file() or not done.is_file()):
            raise ValueError("Incomplete timing or model decision")
        if not already and (dest.exists() or clock.exists() or done.exists()):
            raise ValueError("Missing reservation")
        launched = p.save(home / "reserved.json", record, verify=verify)
        replay = verify or done.exists() or clock.exists()
        reply = root / "transfers/initial/cache" / origin["batch"] / "responses.json"
        result = runner.run(
            packet,
            request,
            dest,
            model=profile["model"],
            repetition=profile["repetition"],
            verify=replay,
            replies=() if replay else ((reply, origin["replies"]),),
        )
        obj = ids.read(dest / "result.json", result[p.SEAL])
        turns = obj["language"]["turns"]
        if (
            obj["language"]["policy"] != "static"
            or obj["language"]["profile"] != profile
            or len(turns) != 1
            or turns[0]["replies"] != origin["replies"]
            or turns[0]["plan"] != origin["batch"]
            or obj["sketch_requests"] != 4
            or obj["charged"] > 40
            or result.get("extra_starts", 0) > 20
        ):
            raise ValueError("Changed static method or graph parent")
        export = {
            "launch": launched,
            "result": result,
            "raw": p.sha(dest / "result.json"),
        }
        if not replay:
            cpu = time.process_time_ns()
            old = origin["timing"]
            p.save(
                clock,
                {
                    "reservation": launched,
                    "process_cpu_ns": cpu,
                    "provider_client_cpu_ns": old["cpu_ns"],
                    "interrupted": already or old["continued"],
                    "result": result[p.SEAL],
                },
            )
        cost = p.load(clock)
        if cost["reservation"] != launched or cost["result"] != result[p.SEAL]:
            raise ValueError("Changed timing ancestry")
        return p.save(
            done, export | {"cost": cost, "common": common(cost)}, verify=verify
        )


def _start(task: tuple) -> tuple:
    history, root, label, pin, verify = task
    env = os.environ.copy()
    env.update(dict.fromkeys(BLAS, "1"))
    home = root / "static" / label
    flags = ["--verify"] if verify else []
    now = time.monotonic_ns()
    cmd = [
        sys.executable,
        "-B",
        "-m",
        __spec__.name if __spec__ else __name__,
        str(history),
        str(root),
        pin,
        "--piece",
        label,
        *flags,
    ]
    line = subprocess.check_output(cmd, text=True, env=env).strip().splitlines()[-1]
    val = p.load(home / "done.json", line)
    elapsed = time.monotonic_ns() - now
    if not verify and not (home / "elapsed.json").exists():
        p.save(home / "elapsed.json", {"decision": line, "wall_ns": elapsed})
    if p.load(home / "elapsed.json")["decision"] != line:
        raise ValueError("Wall record points to another model")
    print(
        "checked" if verify else "complete",
        label,
        line,
        round(val["cost"]["process_cpu_ns"] / 1e9, 3),
        flush=True,
    )
    return (label, line)


def run(
    history: Path,
    root: Path,
    bundle: str,
    workers: int,
    *,
    verify: bool = False,
    ready_only: bool = False,
):
    if not 1 <= workers <= 8:
        raise ValueError("Choose one to eight CPU workers")
    plan = plans.register(history, root)
    if plan["bundle"] != bundle:
        raise ValueError("Unexpected training or generation plan")
    folder = root / "transfers/initial"
    jobs = batch.jobs(folder, bundle)
    records = {}
    queue = []
    for label, _, _, tag in jobs:
        if ready_only and not (folder / "cache" / tag / "timing.json").is_file():
            continue
        item = root / "static" / label / "done.json"
        if item.is_file() and not verify:
            receipt = p.load(item)
            original = source(root, label, bundle)
            reserved = p.load(item.parent / "reserved.json", receipt["launch"])
            if (
                reserved["inputs"] != original
                or reserved["key"] != label
                or reserved["code"] != p.sha(Path(__file__))
                or p.sha(item.parent / "run/result.json") != receipt["raw"]
                or p.load(item.parent / "elapsed.json")["decision"] != p.digest(receipt)
            ):
                raise ValueError("Modified cached job")
            records[label] = p.digest(receipt)
        else:
            queue.append((history, root, label, bundle, verify))
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        records.update(pool.map(_start, queue))
    if ready_only:
        return {"ready": len(records), "total": len(jobs)}
    transfer = batch.run(folder, bundle)
    if len(records) != len(jobs):
        raise ValueError("Incomplete run")
    path = root / "static" / "manifest.json"
    return {
        "count": len(records),
        p.SEAL: p.save(
            path,
            {
                "batch": bundle,
                "transfer": transfer,
                "records": records,
                "clock": p.sha(Path(__file__)),
                "study": plan["study"],
            },
            verify=verify,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("bundle")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--ready-only", action="store_true")
    parser.add_argument("--piece", help=argparse.SUPPRESS)
    a = parser.parse_args()
    if a.piece:
        print(_piece(a.history, a.root, a.piece, a.bundle, verify=a.verify))
    else:
        print(
            p.encode(
                run(
                    a.history,
                    a.root,
                    a.bundle,
                    a.workers,
                    verify=a.verify,
                    ready_only=a.ready_only,
                )
            ).decode()
        )


if __name__ == "__main__":
    main()
