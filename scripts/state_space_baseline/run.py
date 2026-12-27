"""Qualify the state-space baseline on clean training packets. No other file is read.

    python -m scripts.state_space_baseline.run fit --packets PACKETS --output OUT
    python -m scripts.state_space_baseline.run report --packets PACKETS --output OUT

``fit`` works on three sets of fitting events per packet: all 16 events and each of the
two registered halves. Inside a set, whole-event folds choose the latent size, for the
nonlinear and for the linear model. The choice is sealed before any forecast of omitted
events exists. ``report`` then checks and scores the forecasts with the benchmark's own
code. Persistence needs no fit.

Every fit is a file of its own, so an interrupted run continues where it stopped. The
plan is sealed first: a run with other settings, packets, halves or source code needs a
new folder. Failed fits and failed forecasts are kept and counted. Nothing falls back to
another model. Set the thread variables of the numerical library to 1; the workers
already use the processors.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import numpy as np
import scipy

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.benchmarks.expansion import accuracy, folds, release
from autoformalism.benchmarks.expansion.submission import Contract, check
from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.research.formal_task import Task as FormalTask
from scripts.state_space_baseline import model, training
from scripts.state_space_baseline.model import Layout
from scripts.state_space_baseline.training import (
    Events,
    Model,
    Scaling,
    Settings,
    errors,
    fit,
    rollout,
)

SUBSETS = ("all", "A", "B")
ARMS = ("state_space", "linear")
REFINED = 4  # Runge-Kutta steps per knot interval when folds are compared
STEP_GAP = 1e-3  # largest allowed effect of halving the step, in output SD
FINEST = 64
REFITS = 4  # random starts of the final fit


@dataclass(frozen=True)
class Job:
    """One fit. Without a fold it uses all fitting events of its subset."""

    packet: str
    subset: str
    arm: str
    latent: int
    fold: int | None
    start: int

    @property
    def path(self) -> str:
        part = "refit" if self.fold is None else f"fold{self.fold}"
        name = f"z{self.latent}_{part}_start{self.start}.json"
        return f"fits/{self.packet}/{self.subset}/{self.arm}/{name}"


@cache
def _packet(packets: Path, name: str) -> tuple[Events, dict[str, str]]:
    packet = release.read_learner(packets / name)
    if packet.observation["percent"] != 0:
        raise ValueError(f"{name}: this qualification uses clean packets only")
    domains = FormalTask.model_validate(packet.task).domains
    return Events.from_rows(packet.train["rows"], domains), domains


@cache
def _halves(path: Path) -> dict[str, dict]:
    record = json.loads(path.read_text())
    if record["protocol"] != folds.PROTOCOL:
        raise ValueError("these are not the registered halves")
    return {h["packet"]: {"system": k} | h for k, h in record["halves"].items()}


def _members(events: Events, halves: dict, subset: str) -> list[int]:
    """Fitting events of a subset, in the delivered order."""
    if subset == "all":
        return list(range(len(events.names)))
    return [i for i, n in enumerate(events.names) if n in halves[subset]["fit"]]


# ------------------------------------------------------------------------------ fits
def _run(args: tuple[Path, Path, Path, Settings, Job]) -> str:
    """Fit one job unless its file exists, and seal the result."""
    packets, halves, out, settings, job = args
    path = out / job.path
    if path.exists():
        return "kept"
    events, _ = _packet(packets, job.packet)
    chosen = _members(events, _halves(halves)[job.packet], job.subset)
    held = []
    if job.fold is not None:
        held = [i for k, i in enumerate(chosen) if k % settings.folds == job.fold]
        chosen = [i for i in chosen if i not in held]
    found = fit(
        events.take(chosen), job.latent, job.start, settings, job.arm == "linear"
    )
    record = {
        "job": asdict(job),
        "fitting_events": [events.names[i] for i in chosen],
        "loss": found.loss if np.isfinite(found.loss) else None,
        "effort": asdict(found.effort),
    }
    if held:
        subset = _members(events, _halves(halves)[job.packet], job.subset)
        sd = events.take(subset).outputs.std(axis=(0, 2))
        part = events.take(held)
        error = errors(rollout(found, part, REFINED), part, sd)
        record["held_out"] = {
            n: float(e) if np.isfinite(e) else None
            for n, e in zip(part.names, error, strict=True)
        }
    else:
        s = found.scaling
        record["model"] = {
            "layout": asdict(found.layout),
            "parameters": found.parameters.tolist(),
            "scaling": {
                k: v.tolist() if isinstance(v, np.ndarray) else v
                for k, v in ((k, getattr(s, k)) for k in s.__dataclass_fields__)
            },
        }
    seal(path, record)
    return "fitted"


def _best(records: Iterable[dict]) -> dict | None:
    """The start with the smallest training loss; held-out errors play no part."""
    done = [r for r in records if r["loss"] is not None]
    return min(done, key=lambda r: r["loss"]) if done else None


def choose(out: Path, packet: str, subset: str, arm: str, settings: Settings) -> dict:
    """Latent size with the smallest mean held-out error of whole events.

    A size that failed on more held-out events is worse than one that failed on fewer.
    Equal sizes are decided for the smaller one.
    """
    table = {}
    for latent in settings.latent:
        held = {}
        for fold in range(settings.folds):
            jobs = (
                Job(packet, subset, arm, latent, fold, s)
                for s in range(settings.starts)
            )
            best = _best(read_seal(out / j.path) for j in jobs)
            if best is None:  # no start converged: all events of this fold failed
                some = read_seal(out / Job(packet, subset, arm, latent, fold, 0).path)
                held |= dict.fromkeys(some["held_out"])
            else:
                held |= best["held_out"]
        good = [v for v in held.values() if v is not None]
        table[latent] = {
            "failed_events": len(held) - len(good),
            "mean_error": float(np.mean(good)) if good else None,
            "median_error": float(np.median(good)) if good else None,
        }

    def rank(latent):
        row = table[latent]
        mean = np.inf if row["mean_error"] is None else row["mean_error"]
        return row["failed_events"], mean, latent

    return {"latent": min(table, key=rank), "folds": {str(k): table[k] for k in table}}


# ------------------------------------------------------------------------- forecasts
def _restore(record: dict, settings: Settings) -> Model:
    m = record["model"]
    scaling = {
        k: np.array(v) if isinstance(v, list) else v for k, v in m["scaling"].items()
    }
    return Model(
        Layout(**m["layout"]),
        np.array(m["parameters"]),
        Scaling(**scaling),
        record["loss"],
        settings.refine,
    )


def forecast(found: Model, events: Events) -> tuple[dict, dict]:
    """Submitted events and the numerical record of each.

    The step is halved until that changes the forecast by at most ``STEP_GAP`` SD. An
    event that diverges, or that never reaches this accuracy, is reported as failed.
    """
    submitted, numerics = {}, {}
    sd = found.scaling.sd
    for i, name in enumerate(events.names):
        one, refine = events.take([i]), 1
        curve = coarse = rollout(found, one, 1)
        gap = np.inf
        while refine < FINEST and not gap <= STEP_GAP:
            refine *= 2
            finer = rollout(found, one, refine)
            with np.errstate(invalid="ignore"):
                gap = float(np.max(np.abs(finer - curve)[0].max(axis=1) / sd))
            curve = finer
        good = bool(gap <= STEP_GAP and np.all(np.isfinite(curve)))
        with np.errstate(invalid="ignore"):
            first = float(np.max(np.abs(curve - coarse)[0].max(axis=1) / sd))
        numerics[name] = {
            "refine": refine,
            "gap_sd": gap if np.isfinite(gap) else None,
            "error_of_the_fitting_step_sd": first if np.isfinite(first) else None,
        }
        if good:
            targets = dict(zip(events.channels, curve[0].tolist(), strict=True))
            submitted[name] = {"time": events.time.tolist(), "targets": targets}
        else:
            submitted[name] = {"failed": "the rollout diverged or stayed inaccurate"}
    return submitted, numerics


def _finish(args: tuple[Path, Path, Path, Settings, str, str, str]) -> None:
    """Forecast all events of a packet with the refit of the smallest loss."""
    packets, _, out, settings, packet, subset, arm = args
    path = out / "forecasts" / arm / subset / f"{packet}.json"
    latent = read_seal(out / "choices" / packet / subset / f"{arm}.json")["latent"]
    jobs = (Job(packet, subset, arm, latent, None, s) for s in range(REFITS))
    best = _best(read_seal(out / j.path) for j in jobs)
    events, _ = _packet(packets, packet)
    if best is None:
        failed = {n: {"failed": "no final fit converged"} for n in events.names}
        seal(path, {"fit": None, "events": failed, "numerics": {}})
        return
    submitted, numerics = forecast(_restore(best, settings), events)
    seal(path, {"fit": best["job"], "events": submitted, "numerics": numerics})


# --------------------------------------------------------------------------- commands
def plan(packets: Path, halves: Path, settings: Settings) -> dict:
    """What identifies a run. A file with this content is sealed before any fit."""
    names = sorted(_halves(halves))
    for name in names:
        _packet(packets, name)
    sources = {
        Path(m.__file__).name: release.file_sha256(Path(m.__file__))
        for m in (model, training)
    }
    return {
        "protocol": "state-space-qualification-1",
        "packets": names,
        "halves_sha256": release.file_sha256(halves),
        "settings": json.loads(json.dumps(asdict(settings))),
        "refits": REFITS,
        "step_gap_sd": STEP_GAP,
        "source_sha256": sources | {"run.py": release.file_sha256(Path(__file__))},
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "information": "clean training packets and the registered halves only",
    }


def run(
    packets: Path, halves: Path, out: Path, settings: Settings, workers: int
) -> None:
    """All fits, the sealed choices and the forecasts."""
    seal(out / "plan.json", plan(packets, halves, settings))
    names = sorted(_halves(halves))
    cells = [(p, s, a) for p in names for s in SUBSETS for a in ARMS]
    first = [
        Job(*c, latent, fold, start)
        for c in cells
        for latent in settings.latent
        for fold in range(settings.folds)
        for start in range(settings.starts)
    ]
    with ProcessPoolExecutor(workers) as pool:

        def work(jobs):
            tasks = [(packets, halves, out, settings, j) for j in jobs]
            for i, _ in enumerate(pool.map(_run, tasks), 1):
                if i % 100 == 0 or i == len(tasks):
                    print(f"{i} of {len(tasks)} fits", flush=True)

        work(first)
        final = []
        for packet, subset, arm in cells:
            found = choose(out, packet, subset, arm, settings)
            seal(out / "choices" / packet / subset / f"{arm}.json", found)
            final += [
                Job(packet, subset, arm, found["latent"], None, s)
                for s in range(REFITS)
            ]
        work(final)
        list(pool.map(_finish, [(packets, halves, out, settings, *c) for c in cells]))


def _persistence(events: Events) -> dict:
    out = {}
    for i, name in enumerate(events.names):
        start = events.outputs[i, :, 0]
        flat = {
            k: [float(v)] * len(events.time)
            for k, v in zip(events.channels, start, strict=True)
        }
        out[name] = {"time": events.time.tolist(), "targets": flat}
    return out


def _records(packets: Path, halves: dict, out: Path, packet: str, subset: str) -> dict:
    """Checked and scored events of one packet for every method, by event name."""
    rows = {
        r["trajectory_id"]: r
        for r in release.read_learner(packets / packet).train["rows"]
    }
    events, domains = _packet(packets, packet)
    chosen = {events.names[i] for i in _members(events, halves[packet], subset)}
    starts = {n: {k: v[0] for k, v in r["targets"].items()} for n, r in rows.items()}
    contract = Contract(dict.fromkeys(rows, events.time), starts, domains)
    fitting = accuracy.Fitting.from_rows([rows[n] for n in rows if n in chosen])
    methods = {"persistence": _persistence(events)}
    for arm in ARMS:
        file = out / "forecasts" / arm / subset / f"{packet}.json"
        methods[arm] = read_seal(file)["events"]
    found = {}
    for method, submitted in methods.items():
        verdicts = check(contract, submitted).events
        found[method] = {
            n: {"system": halves[packet]["system"], "event": n, "fitted": n in chosen}
            | accuracy.event_record(
                r["targets"],
                verdicts[n],
                {"initial": starts[n], "inputs": r["external_inputs"]},
                fitting,
                list(domains),
            )
            for n, r in rows.items()
        }
    return found


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(packets: Path, halves_path: Path, out: Path) -> list[dict]:
    """Errors, coverage, chosen sizes, numerical accuracy and effort of a finished run.

    The omitted events of the two halves are pooled with equal weight per event.
    """
    halves, rows, effort = _halves(halves_path), [], []
    for packet in sorted(halves):
        found = {s: _records(packets, halves, out, packet, s) for s in SUBSETS}
        for method in ("persistence", *ARMS):
            replay = list(found["all"][method].values())
            omitted = [
                r for s in "AB" for r in found[s][method].values() if not r["fitted"]
            ]
            row = {"system": halves[packet]["system"], "method": method}
            if method in ARMS:
                files = {
                    s: read_seal(out / "forecasts" / method / s / f"{packet}.json")
                    for s in SUBSETS
                }
                sizes = [
                    read_seal(out / "choices" / packet / s / f"{method}.json")["latent"]
                    for s in SUBSETS
                ]
                gaps = [n for f in files.values() for n in f["numerics"].values()]
                row["latent_all_A_B"] = "/".join(map(str, sizes))
                row["largest_step_gap_sd"] = max(
                    (g["gap_sd"] for g in gaps if g["gap_sd"] is not None), default=None
                )
            else:
                row |= {"latent_all_A_B": "", "largest_step_gap_sd": 0.0}
            for name, part in (("replay", replay), ("omitted", omitted)):
                whole = accuracy.summarize(part)
                row[f"{name}_events"] = whole["all"]["requested"]
                row[f"{name}_valid"] = whole["all"]["valid"]
                row[f"{name}_fallback"] = whole["all"]["fallback"]
                row[f"{name}_nmse"] = whole["all"]["nmse"]
                row[f"{name}_raw_nmse"] = whole["all"]["raw_nmse"]
                if name == "omitted":
                    row["omitted_start_inside_nmse"] = whole["start_inside"]["nmse"]
                    row["omitted_start_outside_nmse"] = whole["start_outside"]["nmse"]
            rows.append(row)
        for path in sorted((out / "fits" / packet).rglob("*.json")):
            r = read_seal(path)
            effort.append(r["job"] | {"loss": r["loss"]} | r["effort"])
    _csv(out / "summary.csv", rows)
    _csv(out / "effort.csv", effort)
    seal(out / "report.json", {"summary": content_sha256(rows), "fits": len(effort)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "report"))
    parser.add_argument("--packets", required=True, type=Path)
    parser.add_argument("--halves", type=Path, default=folds.REGISTERED)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2)
    )
    args = parser.parse_args()
    if args.command == "fit":
        run(args.packets, args.halves, args.output, Settings(), args.workers)
        return
    for row in report(args.packets, args.halves, args.output):
        print(row)


if __name__ == "__main__":
    main()
