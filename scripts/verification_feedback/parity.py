"""Rebuild exactly four development events per system with the v2.3 evaluator.

Run in the external v2.3 release checkout after the forecast lock, forward and
reverse predictions, and v2.2 development scores exist. No constructor import.
"""

from __future__ import annotations

import argparse
import subprocess
from hashlib import sha256
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

RELEASE = "3c30bcdabbbdcf13a5db94d9a079a63c1bc34033"
EVENTS = 4


def select(events):
    batch = [e for e in events if e.split == "validation"]
    if len(batch) != EVENTS or len({e.event_id for e in batch}) != EVENTS:
        raise ValueError("Different development roster")
    return sorted(batch, key=lambda e: sha256(e.event_id.encode()).hexdigest())


def validate_scores(first: list[dict], second: list[dict]):
    """Only the additional role annotation can differ."""
    if len(first) != EVENTS or any(
        v.get("role") != "forecast" or {k: x for k, x in v.items() if k != "role"} != u
        for u, v in zip(first, second, strict=True)
    ):
        raise ValueError("Different development score")


def crosscheck(folder: Path, pilot: Path, pin: str, score: str) -> str:
    from autoformalism.benchmarks.expansion import (
        accuracy,
        answer_key,
        grid,
        holdout,
        release,
        simulate,
        submission,
        systems,
    )
    from scripts.benchmark_expansion import package

    root = Path.cwd()
    if (
        root / "src/autoformalism/benchmarks/expansion" != release.PACKAGE
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        != RELEASE
    ):
        raise ValueError("Use the v2.3 release")
    subprocess.run(
        ["git", "diff", "--quiet", RELEASE, "--", "src", "scripts", str(grid.GRID)],
        check=True,
    )
    book = ids.read(folder / "lock.json", pin)
    manifest = ids.read(folder / "scores/manifest.json", score)
    sealed = manifest["predictions"]
    ids.read(
        folder / "predictions/replay.json",
        ids.content_hash({"lock": pin, "predictions": sealed}),
    )
    questions = ids.read(folder / "requests/manifest.json", manifest["requests"])
    predictions = ids.read(folder / "predictions/manifest.json", sealed)
    ids.read(folder / "reversed.json", ids.content_hash({"lock": pin}))
    if (
        book["phase"] != "development-validation-only-1"
        or book["events"] != EVENTS
        or predictions["request"] != manifest["requests"]
        or any(
            v["lock"] != pin or v["tasks"].keys() != book["tasks"].keys()
            for v in (manifest, predictions, questions)
        )
    ):
        raise ValueError("Incomplete or different development comparison")
    roster = {
        v.name: v
        for v in grid.load()
        if v.clean and v.tier == "hard" and v.naming == "named" and v.law == "canonical"
    }
    if len(roster) != len(book["tasks"]) or {
        v["condition"] for v in book["tasks"].values()
    } != set(roster):
        raise ValueError("Changed public tasks")
    checks = {}
    for key, item in sorted(book["tasks"].items()):
        where = pilot / "intake" / item["packet"]
        if item["files"] != {n: ids.sha(where / n) for n in release.LEARNER_FILES}:
            raise ValueError("Mismatched training files")
        pkt = release.read_learner(where)
        fit = accuracy.Fitting.from_rows(pkt.train["rows"])
        row = roster[item["condition"]]
        if (
            item["system"] != row.system
            or fit.scales != item["scales"]
            or len(pkt.train["rows"]) != 16
            or pkt.observation["percent"]
        ):
            raise ValueError("Changed scales or observation regime")
        asks = ids.read(
            folder / "requests" / key / "questions.json", questions["tasks"][key]
        )
        replies = ids.read(
            folder / "predictions" / key / "curves.json", predictions["tasks"][key]
        )
        accepted = ids.read(
            folder / "scores" / key / "results.json", manifest["tasks"][key]
        )
        if (
            any(v["key"] != key or v["lock"] != pin for v in (asks, replies, accepted))
            or replies["request"] != asks[ids.DIGEST]
            or accepted["request"] != manifest["requests"]
            or accepted["predictions"] != sealed
            or set(item["choices"]) != accepted["scores"].keys()
        ):
            raise ValueError("Inconsistent receipts")
        system = systems.SYSTEMS[row.system]
        events = select(holdout.development(system))
        run = simulate.integrate(system, row.law, events)
        public, truth = package.future_requests(
            system, run, events, "validation", row.tier, row.naming, item["packet"]
        )
        if truth != accepted["truth"] or public != asks["request"]:
            raise ValueError("Different trajectory or public schedule")
        verified = answer_key.verify(
            public,
            pkt.task,
            truth,
            packet=item["packet"],
            phase="validation",
            roles=package.roles(events, "validation"),
        )
        answer_key.one_system(verified, pkt.train["rows"], fit.scales)
        for name in item["choices"]:
            curves = {
                s: z["forecasts"][name]["curve"]
                for s, z in replies["responses"].items()
            }
            proposal = submission.check(verified.contract, curves)
            if proposal.problems or not all(r.valid for r in proposal.events.values()):
                raise ValueError("Invalid curve")
            compared = accuracy.system_records(
                row.system, verified, proposal, fit, list(fit.scales)
            )
            validate_scores(accepted["scores"][name], locks.plain(compared))
        checks[key] = {
            "scored": len(item["choices"]) * EVENTS,
            "truth": ids.content_hash(truth),
        }
        print(key, len(item["choices"]), flush=True)
    return ids.write(
        folder / "parity.json",
        {
            "lock": pin,
            "source": ids.sha(Path(__file__)),
            "release": RELEASE,
            "scores": score,
            "checks": checks,
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("lock")
    parser.add_argument("score")
    a = parser.parse_args()
    with _lock(a.folder / "review"):
        print(crosscheck(a.folder, a.pilot, a.lock, a.score))
