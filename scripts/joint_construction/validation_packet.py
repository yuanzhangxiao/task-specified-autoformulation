"""Development evaluator for the separate benchmark expansion checkout.

Run with v2.2 on PYTHONPATH. No predictor import. The requests step evaluates
only the measurement at the declared start. Only the score step can integrate,
after every prediction has been committed twice, in opposite orders.
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess
from hashlib import sha256
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.formal_evaluation import requests
from scripts.graph_release import locks

RELEASE = "007a92dd3f94c23bd5393f45779125499e8fd039"
EVENTS = 4


def checked_events(descriptors) -> list:
    chosen = [e for e in descriptors if e.split == "validation"]
    if len(chosen) != EVENTS or len({e.event_id for e in chosen}) != EVENTS:
        raise ValueError("Require four distinct development validation events")
    return sorted(chosen, key=lambda e: sha256(e.event_id.encode()).hexdigest())


def schedules(system, row, events, packet: str) -> dict:
    """Construct from input knots and t=0 only, without integrating a trajectory."""
    from autoformalism.benchmarks.expansion.candidates import rendering, tier_outputs
    from autoformalism.benchmarks.expansion.events import clock, event_knots
    from autoformalism.benchmarks.expansion.simulate import initial_state

    names = rendering(system, row.tier, row.naming)
    batch = []
    for i, e in enumerate(checked_events(events)):
        commands = event_knots(system, e)
        start = initial_state(system, row.law, e)
        obs = system.output_values(start[:, None], commands[:, :1])
        design = {
            "time": clock(system).tolist(),
            "inputs": {
                names[q.key]: commands[j].tolist() for j, q in enumerate(system.inputs)
            },
            "initial": {
                names[k]: float(obs[k][0]) for k in tier_outputs(system, row.tier)
            },
            "auxiliaries": {},
            "covariates": {},
        }
        batch.append({"slot": requests._key(packet, i, design), "schedule": design})
    return {"packet": packet, "batch": batch}


def check_answers(public: dict, private: dict):
    """Reject missing, duplicate, transposed or inconsistent event matches."""
    ids.exact(private, {"packet", "phase", "answers"})
    slots = {r["slot"]: r["schedule"] for r in public["batch"]}
    keys = [a["slot"] for a in private["answers"]]
    labels = [a["event"] for a in private["answers"]]
    if (
        private["packet"] != public["packet"]
        or private["phase"] != "validation"
        or len(keys) != EVENTS
        or len(slots) != len(public["batch"])
        or len(slots) != EVENTS
        or set(keys) != set(slots)
        or any(not isinstance(s, str) or not s.strip() for s in labels)
        or len(set(labels)) != EVENTS
    ):
        raise ValueError("Different validation key")
    for entry in private["answers"]:
        ids.exact(entry, {"slot", "event", "targets"})
        q = slots[entry["slot"]]
        ids.exact(entry["targets"], set(q["initial"]))
        for k, v in entry["targets"].items():
            if (
                not isinstance(v, list)
                or len(v) != len(q["time"])
                or any(type(n) not in (int, float) or not math.isfinite(n) for n in v)
                or v[0] != q["initial"][k]
            ):
                raise ValueError("Bad evaluation values, clock length or starts")


def check_predictions(questions: dict, payload: dict, choices: list[str]):
    batch = questions["batch"]
    slots = {r["slot"]: r["schedule"] for r in batch}
    if (
        len(batch) != len(slots)
        or len(slots) != EVENTS
        or len(set(choices)) != len(choices)
    ):
        raise ValueError("Duplicated schedule or method")
    ids.exact(payload, set(slots))
    for slot, q in slots.items():
        ids.exact(payload[slot], {"design", "forecasts"})
        if payload[slot]["design"] != ids.content_hash(q):
            raise ValueError("Changed schedule")
        ids.exact(payload[slot]["forecasts"], set(choices))
        for result in payload[slot]["forecasts"].values():
            ids.exact(result, {"selected", "served", "supported", "issues", "curve"})
            c = result["curve"]
            ids.exact(c, {"targets", "fallback", "time"})
            if (
                c["time"] != q["time"]
                or c["fallback"] is not (result["served"] != result["selected"])
                or (c["fallback"] and result["supported"])
            ):
                raise ValueError("Clock or fallback mismatch")


def bindings(root: Path, pilot: Path, lock: str):
    """Verify development code and matching training packets before use."""
    from autoformalism.benchmarks.expansion import accuracy, grid, release

    if Path.cwd() / "src/autoformalism/benchmarks/expansion" != release.PACKAGE:
        raise ValueError("Use the v2.2 checkout")
    if (
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        != RELEASE
    ):
        raise ValueError("Different benchmark release")
    subprocess.run(
        ["git", "diff", "--quiet", RELEASE, "--", "src", "scripts", str(grid.GRID)],
        check=True,
    )
    book = ids.read(root / "lock.json", lock)
    if (
        book["phase"] != "development-validation-only-1"
        or book["events"] != EVENTS
        or book["evaluator"] != ids.sha(Path(__file__))
    ):
        raise ValueError("Different evaluation method or phase")
    systems = {
        r.name: r
        for r in grid.load()
        if r.clean and r.tier == "hard" and r.naming == "named" and r.law == "canonical"
    }
    if (
        {item["condition"] for item in book["tasks"].values()} != systems.keys()
        or len(systems) != len(book["tasks"])
        or len({v.system for v in systems.values()}) != 9
    ):
        raise ValueError("Require the entire registered development roster")
    out = {}
    for key, item in book["tasks"].items():
        if not re.fullmatch(r"[a-f0-9]{16}/full", key) or not re.fullmatch(
            r"packet_[a-f0-9]{16}", item["packet"]
        ):
            raise ValueError("Unexpected full training packet")
        row = systems[item["condition"]]
        folder = pilot / "intake" / item["packet"]
        pkt = release.read_learner(folder)
        if (
            row.system != item["system"]
            or item["files"] != {f: ids.sha(folder / f) for f in release.LEARNER_FILES}
            or item["files"]["proposer_prompt.txt"][:16] != key.split("/")[0]
        ):
            raise ValueError("Different training files")
        public = release.training_data(pkt)
        if (
            len(public.rows) != 16
            or public.name != "train"
            or pkt.observation["percent"]
        ):
            raise ValueError("Not the full clean training set")
        fitting = accuracy.Fitting.from_rows(pkt.train["rows"])
        if fitting.scales != item["scales"] or not all(
            v > 0 for v in fitting.scales.values()
        ):
            raise ValueError("Inconsistent full training scales")
        out[key] = (row, item, pkt, fitting)
    return out


def materialize(folder: Path, locked: dict, lock: str):
    from autoformalism.benchmarks.expansion import holdout, submission
    from autoformalism.benchmarks.expansion.systems import SYSTEMS

    done = {}
    for key, (row, item, pkt, _) in locked.items():
        system = SYSTEMS[row.system]
        events = checked_events(holdout.development(system))
        public = schedules(system, row, events, item["packet"])
        submission.Contract.from_request(public, pkt.task)
        record = ids.write(
            folder / key / "questions.json",
            {"lock": lock, "key": key, "request": public},
        )
        done[key] = record[ids.DIGEST]
    return ids.write(folder / "manifest.json", {"lock": lock, "tasks": done})[
        ids.DIGEST
    ]


def validate_all(root: Path, locked: dict, lock: str, ticket: str, predictions: str):
    """Match coverage and verify all predictions before the first integration."""
    from autoformalism.benchmarks.expansion import submission

    requests_book = ids.read(root / "requests/manifest.json", ticket)
    replies = ids.read(root / "predictions/manifest.json", predictions)
    replay = {"lock": lock, "predictions": predictions}
    ids.read(root / "predictions/replay.json", ids.content_hash(replay))
    if (
        replies["lock"] != lock
        or requests_book["lock"] != lock
        or replies["request"] != ticket
        or set(replies["tasks"]) != set(locked)
        or set(requests_book["tasks"]) != set(locked)
    ):
        raise ValueError("Unpaired or incomplete forecasts")
    results = {}
    for k, (_, item, pkt, _) in locked.items():
        ask = ids.read(
            root / "requests" / k / "questions.json", requests_book["tasks"][k]
        )
        reply = ids.read(root / "predictions" / k / "curves.json", replies["tasks"][k])
        if (
            any(x["lock"] != lock or x["key"] != k for x in (ask, reply))
            or reply["request"] != ask[ids.DIGEST]
            or ask["request"]["packet"] != item["packet"]
        ):
            raise ValueError("Different evaluation packet")
        check_predictions(ask["request"], reply["responses"], item["choices"])
        contract = submission.Contract.from_request(ask["request"], pkt.task)
        forecasts = {}
        for label in item["choices"]:
            values = {
                slot: r["forecasts"][label]["curve"]
                for slot, r in reply["responses"].items()
            }
            judged = submission.check(contract, values)
            if judged.problems or not all(f.valid for f in judged.events.values()):
                raise ValueError(
                    "Incomplete or invalid curve. Withhold the overall mean."
                )
            forecasts[label] = judged
        results[k] = (ask["request"], forecasts)
    return results


def score(
    root: Path,
    locked: dict,
    lock: str,
    ticket: str,
    predictions: str,
    *,
    replay: bool = False,
):
    """Validate the benchmark request reconstruction and use its own scoring library."""
    from autoformalism.benchmarks.expansion import accuracy, holdout
    from autoformalism.benchmarks.expansion.simulate import integrate
    from autoformalism.benchmarks.expansion.systems import SYSTEMS
    from scripts.benchmark_expansion.package import future_requests

    responses = validate_all(root, locked, lock, ticket, predictions)
    folder = root / "scores"
    output = {}
    for key in sorted(locked, reverse=replay):
        row, item, _, fitting = locked[key]
        path = folder / key / "results.json"
        public, forecasts = responses[key]
        tags = {"lock": lock, "request": ticket, "predictions": predictions, "key": key}
        if path.exists() and not replay:
            from autoformalism.rebuttal.prefit_replay import sealed_read

            saved = sealed_read(path)
            if any(saved[k] != v for k, v in tags.items()):
                raise ValueError("Changed validation receipt")
            answers = saved["truth"]
        else:
            system = SYSTEMS[row.system]
            events = checked_events(holdout.development(system))
            run = integrate(system, row.law, events)
            actual, answers = future_requests(
                system, run, events, "validation", row.tier, row.naming, item["packet"]
            )
            if actual != public or [v["event"] for v in answers["answers"]] != [
                e.event_id for e in events
            ]:
                raise ValueError("Starts or commands differ from the benchmark request")
        check_answers(public, answers)
        scored = {
            name: accuracy.system_records(
                row.system,
                answers["answers"],
                public,
                curves,
                fitting,
                list(fitting.scales),
            )
            for name, curves in forecasts.items()
        }
        report = ids.write(
            path, locks.plain({**tags, "truth": answers, "scores": scored})
        )
        output[key] = report[ids.DIGEST]
        print("Scored", key, len(answers["answers"]), flush=True)
    return ids.write(
        folder / "manifest.json",
        {
            "lock": lock,
            "requests": ticket,
            "predictions": predictions,
            "tasks": output,
        },
    )[ids.DIGEST]


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("requests", "score"))
    p.add_argument("root", type=Path)
    p.add_argument("pilot", type=Path)
    p.add_argument("lock")
    p.add_argument("--requests")
    p.add_argument("--predictions")
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    locked = bindings(a.root, a.pilot, a.lock)
    with _lock(a.root / ("scores" if a.mode == "score" else "requests")):
        if a.mode == "requests" and not (a.requests or a.predictions or a.replay):
            print(materialize(a.root / "requests", locked, a.lock))
        elif a.mode == "score" and a.requests and a.predictions:
            print(
                score(
                    a.root, locked, a.lock, a.requests, a.predictions, replay=a.replay
                )
            )
        else:
            p.error("Only scoring takes the two request and prediction commitments")


if __name__ == "__main__":
    cli()
