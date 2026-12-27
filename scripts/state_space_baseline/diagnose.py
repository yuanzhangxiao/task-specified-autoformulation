"""Describe a finished baseline run. Nothing is fitted, chosen or forecast again.

    python -m scripts.state_space_baseline.diagnose --packets PACKETS --run RUN \
        --output NEW_FOLDER

The registered results are those of ``run report``. This command reads the sealed fits
and forecasts of the same run and adds tables that explain them. No table replaces a
registered number, and none was used to choose a model.

* ``behaviour.csv``: the training contrasts, on the replay of all events and on omitted
  events. Every curve passes the submission check first, so a curve that breaks its
  constraint is no evidence. An omitted contrast needs all of its runs, except the
  undisturbed one, among the events that one fitted model has never seen.
* ``ranges.csv``: valid forecasts beyond the largest possible value of an output.
* ``errors.csv`` and ``suite.json``: mean, median, worst event and share of the worst
  events for every system, and the means over systems and over equation families.
* ``objectives.csv``: the training objective of every final fit, integrated with finer
  steps. It shows whether another start would have won. Fitting events only.
* ``early.csv``: the smallest early differences behind three contrasts, at the issued
  step and at a finer one.
* ``time.csv``: processor time of every fitting set. The fits carry their own time; the
  numerical checks are timed here, once more, on this machine.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.benchmarks.expansion import accuracy, clauses, folds, ranges, release
from autoformalism.benchmarks.expansion.submission import Contract, Submission, check
from autoformalism.benchmarks.expansion.systems import SYSTEMS, System
from scripts.state_space_baseline import run
from scripts.state_space_baseline.model import simulate
from scripts.state_space_baseline.training import Events, Settings, errors, rollout

METHODS = ("state_space", "linear", "persistence")
TIER, NAMING = "hard", "named"  # of all primary packets
FINE = 16  # Runge-Kutta steps per knot interval for the check of the objectives
FINER = 2  # factor between the issued step and the one that tests the early readings


class Finished:
    """One packet of a finished run with its checked forecasts."""

    def __init__(self, packets: Path, out: Path, halves: Mapping, packet: str):
        self.out, self.packet, self.half = out, packet, halves[packet]
        self.system: System = SYSTEMS[self.half["system"]]
        self.events, self.domains = run._packet(packets, packet)
        rows = release.read_learner(packets / packet).train["rows"]
        self.rows = {r["trajectory_id"]: r for r in rows}
        self.starts = {
            n: {k: v[0] for k, v in r["targets"].items()} for n, r in self.rows.items()
        }
        self.contract = Contract(
            dict.fromkeys(self.rows, self.events.time), self.starts, self.domains
        )
        self.names = release.opaque_ids(self.system)  # design name: public name

    def fitted(self, subset: str) -> list[str]:
        chosen = run._members(self.events, self.half, subset)
        return [self.events.names[i] for i in chosen]

    def fitting(self, subset: str) -> accuracy.Fitting:
        return accuracy.Fitting.from_rows([self.rows[n] for n in self.fitted(subset)])

    def file(self, method: str, subset: str) -> dict:
        path = self.out / "forecasts" / method / subset / f"{self.packet}.json"
        return read_seal(path)

    def forecasts(self, method: str, subset: str) -> Submission:
        """The sealed forecasts after the submission check."""
        if method == "persistence":
            return check(self.contract, run._persistence(self.events))
        return check(self.contract, self.file(method, subset)["events"])

    def precision(self, method: str, subset: str) -> dict[str, float]:
        """Largest effect of the last halving of the step on every event, in SD."""
        if method == "persistence":
            return dict.fromkeys(self.rows, 0.0)
        found = self.file(method, subset)["numerics"]
        return {n: v["gap_sd"] for n, v in found.items() if v["gap_sd"] is not None}

    def truth(self, sd: Mapping, contrasts=None) -> list[dict]:
        def curve(event, output):
            return np.asarray(self.rows[self.names[event]]["targets"][output], float)

        return clauses.readings(self.system, curve, sd, contrasts, accuracy=0.0)


# ------------------------------------------------------------------------- behaviour
def omitted_contrasts(system: System, omitted: Iterable[str]) -> list:
    """Named contrasts whose runs were all omitted, except the undisturbed control.

    ``omitted`` holds design names. No run is replaced by another one.
    """
    omitted, out = set(omitted), []
    for c in clauses.CONTRASTS[system.key]:
        runs = {f"train_{n}" for n in (c.event, c.control, c.options.get("later")) if n}
        needed = runs - {folds.ANCHOR}
        if needed and needed <= omitted:
            out.append(c)
    return out


def _needed(found: Finished, c: clauses.Contrast) -> list[str]:
    runs = (c.event, c.options.get("later"), c.control)
    return [found.names[f"train_{n}"] for n in runs if n]


def behaviour(found: Finished) -> list[dict]:
    """Every contrast of one packet for every method, on replays and omitted events."""
    system, rows = found.system, []
    for subset in run.SUBSETS:
        fitted = set(found.fitted(subset))
        names = {k for k, v in found.names.items() if v not in fitted}
        contrasts = (
            list(clauses.CONTRASTS[system.key])
            if subset == "all"
            else omitted_contrasts(system, names)
        )
        if not contrasts:
            continue
        sd = found.fitting(subset).scales
        truth = found.truth(sd, contrasts)
        for method in METHODS:
            submitted = found.forecasts(method, subset)
            precision = found.precision(method, subset)
            replay = clauses.replayed(
                system,
                submitted,
                found.names,
                sd,
                contrasts,
                lambda e, p=precision: p.get(found.names[e], np.inf),
            )
            compared = clauses.compare(system, truth, replay, contrasts)
            for c, r in zip(contrasts, compared, strict=True):
                needed = _needed(found, c)
                rows.append(
                    {
                        "system": system.key,
                        "method": method,
                        "events": "replay" if subset == "all" else "omitted",
                        "fitted_on": subset,
                        "contrast": c.key,
                        "runs": " ".join(needed),
                        "invalid_runs": " ".join(
                            n for n in needed if not submitted.events[n].valid
                        ),
                        "behaviour": clauses.behaviour(r),
                        "own_level_behaviour": clauses.own_level(r),
                    }
                    | {k: v for k, v in r.items() if k not in ("system", "contrast")}
                )
    return rows


# ---------------------------------------------------------------------------- errors
def records(found: Finished) -> dict[str, list[dict]]:
    """Scored events of every method: the replay, and the omitted events of a half."""
    bounds = ranges.upper_bounds(found.system, TIER, NAMING)
    out: dict[str, list[dict]] = {m: [] for m in METHODS}
    for subset in run.SUBSETS:
        fitting, fitted = found.fitting(subset), set(found.fitted(subset))
        for method in METHODS:
            submitted = found.forecasts(method, subset)
            for n, r in found.rows.items():
                if subset != "all" and n in fitted:
                    continue
                schedule = {"initial": found.starts[n], "inputs": r["external_inputs"]}
                out[method].append(
                    {
                        "system": found.system.key,
                        "event": n,
                        "events": "replay" if subset == "all" else "omitted",
                        "fitted_on": subset,
                    }
                    | accuracy.event_record(
                        r["targets"],
                        submitted.events[n],
                        schedule,
                        fitting,
                        list(found.domains),
                        bounds,
                    )
                )
    return out


def _share(part: float, total: float) -> float | None:
    """A part of a sum; an exact forecast has no error to share out."""
    return part / total if total else None


def error_rows(scored: Mapping[str, list[dict]]) -> list[dict]:
    """Mean, median and tail of every system. A mean over invalid events is withheld."""
    rows = []
    for method, found in scored.items():
        for events in ("omitted", "replay"):
            for key in SYSTEMS:
                part = [r for r in found if (r["system"], r["events"]) == (key, events)]
                if not part:
                    continue
                whole = accuracy.summarize(part)["all"]
                row = {"method": method, "events": events, "system": key}
                row |= {
                    k: whole[k] for k in ("requested", "valid", "valid_beyond_range")
                }
                row["mean_nmse"] = whole["nmse"]
                worst = {"worst_event": "", "worst_nmse": None, "median_nmse": None}
                worst |= {"share_of_the_worst": None, "mean_without_the_worst": None}
                if whole["nmse"] is not None:
                    part.sort(key=lambda r: -r["nmse"])
                    values = [r["nmse"] for r in part]
                    worst = {
                        "median_nmse": float(np.median(values)),
                        "worst_event": part[0]["event"],
                        "worst_nmse": values[0],
                        "share_of_the_worst": _share(values[0], sum(values)),
                        "mean_without_the_worst": float(np.mean(values[1:]))
                        if len(values) > 1
                        else None,
                    }
                rows.append(row | worst)
    return rows


def suite(rows: list[dict]) -> dict:
    """Means over systems and over equation families, beside the median system."""
    out: dict[str, dict] = {}
    for method in METHODS:
        for events in ("omitted", "replay"):
            part = [r for r in rows if (r["method"], r["events"]) == (method, events)]
            if not part:
                continue
            means = {r["system"]: r["mean_nmse"] for r in part}
            counts = {
                k: sum(r[k] for r in part)
                for k in ("requested", "valid", "valid_beyond_range")
            }
            found: dict = {"systems": len(part), **counts}
            if all(v is not None for v in means.values()):
                families = defaultdict(list)
                for k, v in means.items():
                    families[SYSTEMS[k].family].append(v)
                largest = sorted(means, key=means.get, reverse=True)[:3]
                found |= {
                    "mean_over_systems": float(np.mean(list(means.values()))),
                    "median_system": float(np.median(list(means.values()))),
                    "families": len(families),
                    "mean_over_families": float(
                        np.mean([np.mean(v) for v in families.values()])
                    ),
                    "three_largest": largest,
                    "share_of_the_three_largest": _share(
                        sum(means[k] for k in largest), sum(means.values())
                    ),
                }
            out.setdefault(method, {})[events] = found
    return out


def range_rows(scored: Mapping[str, list[dict]]) -> list[dict]:
    """Every forecast beyond the largest possible value of an output."""
    return [
        {
            "system": r["system"],
            "method": method,
            "events": r["events"],
            "fitted_on": r["fitted_on"],
            "event": r["event"],
            "output": output,
            "valid_under_the_stated_constraint": r["status"] == "valid",
            **v,
        }
        for method, found in scored.items()
        for r in found
        for output, v in r["beyond_range"].items()
    ]


# ------------------------------------------------------------------- final fits again
def _final(found: Finished, method: str, subset: str) -> list[dict]:
    """The records of all starts of the final fit, with the chosen latent size."""
    folder = found.out / "choices" / found.packet / subset
    latent = read_seal(folder / f"{method}.json")["latent"]
    jobs = (
        run.Job(found.packet, subset, method, latent, None, s)
        for s in range(run.REFITS)
    )
    return [read_seal(found.out / j.path) for j in jobs]


def _objective(record: dict, events: Events, settings: Settings, refine: int) -> float:
    """The training objective of a fit with a given number of steps per interval."""
    model = run._restore(record, settings)
    found = simulate(
        model.layout,
        model.parameters,
        model.scaling.start(events.outputs[:, :, 0]),
        events.inputs,
        events.steps,
        model.scaling.features,
        refine,
    )
    if found is None:  # an event diverges, as it would in the fit
        return float("inf")
    values = errors(model.scaling.physical(found)[0], events, model.scaling.sd)
    penalty = settings.ridge * float(model.parameters @ model.parameters)
    return float(np.mean(values)) + penalty


def objective_rows(found: Finished, settings: Settings, fine: int = FINE) -> list[dict]:
    """The objective of every start of a final fit, coarse as fitted and refined."""
    rows = []
    for subset in run.SUBSETS:
        chosen = run._members(found.events, found.half, subset)
        events = found.events.take(chosen)
        for method in run.ARMS:
            issued = found.file(method, subset)["fit"]
            for r in _final(found, method, subset):
                rows.append(
                    {
                        "system": found.system.key,
                        "method": method,
                        "fitted_on": subset,
                        "latent": r["job"]["latent"],
                        "start": r["job"]["start"],
                        "issued": r["job"] == issued,
                        "objective_as_fitted": r["loss"],
                        "objective_refined": _objective(r, events, settings, fine),
                    }
                )
    return rows


def winners(rows: list[dict]) -> dict[str, dict]:
    """How often the issued start still has the smallest refined objective."""
    cells = defaultdict(list)
    for r in rows:
        cells[r["method"], r["system"], r["fitted_on"]].append(r)
    out: dict[str, Counter] = {m: Counter() for m in run.ARMS}
    for (method, _, _), part in cells.items():
        best = min(part, key=lambda r: r["objective_refined"])
        out[method]["sets"] += 1
        out[method]["starts"] += len(part)
        out[method]["issued_start_still_best"] += best["issued"]
    return {m: dict(c) for m, c in out.items()}


def early_rows(found: Finished, settings: Settings) -> list[dict]:
    """The early readings of the issued model, at the issued step and at a finer one."""
    system, rows = found.system, []
    chosen = [
        c for c in clauses.CONTRASTS[system.key] if clauses.MEASURES[c.measure].spread
    ]
    for subset in run.SUBSETS if chosen else ():
        sd = found.fitting(subset).scales
        for method in run.ARMS:
            file = found.file(method, subset)
            issued = next(
                r for r in _final(found, method, subset) if r["job"] == file["fit"]
            )
            model = run._restore(issued, settings)

            def curve(event, output, factor, model=model, file=file):
                name = found.names[event]
                one = found.events.take([found.events.names.index(name)])
                refine = file["numerics"][name]["refine"] * factor
                return rollout(model, one, refine)[0][list(found.domains).index(output)]

            for c in chosen:
                a, b = (
                    clauses.readings(
                        system, lambda e, k, f=f, get=curve: get(e, k, f), sd, [c], 0.0
                    )[0]
                    for f in (1, FINER)
                )
                rows.append(
                    {
                        "system": system.key,
                        "method": method,
                        "fitted_on": subset,
                        "contrast": c.key,
                        "value": a["value"],
                        "value_at_half_the_step": b["value"],
                        "finest_difference_sd": a["finest_difference"],
                        "finest_difference_at_half_the_step_sd": b["finest_difference"],
                    }
                )
    return rows


# ------------------------------------------------------------------------------ time
def time_rows(found: Finished, settings: Settings) -> list[dict]:
    """Processor minutes of every fitting set: the fits as recorded, the checks anew."""
    rows = []
    for subset in run.SUBSETS:
        members = run._members(found.events, found.half, subset)
        for method in run.ARMS:
            folder = found.out / "fits" / found.packet / subset / method
            fits = [read_seal(p) for p in sorted(folder.glob("*.json"))]
            spent = sum(r["effort"]["cpu_seconds"] for r in fits)
            finals = _final(found, method, subset)
            best = min(finals, key=lambda r: r["loss"])
            model = run._restore(best, settings)
            began = time.process_time()
            run.forecast(model, found.events)
            checks = time.process_time() - began
            began = time.process_time()  # one fold as a sample of the held-out rollouts
            part = found.events.take(members[:: settings.folds])
            rollout(model, part, run.REFINED)
            fold = time.process_time() - began
            held = fold * settings.folds * settings.starts * len(settings.latent)
            rows.append(
                {
                    "system": found.system.key,
                    "method": method,
                    "fitted_on": subset,
                    "fits": len(fits),
                    "fit_minutes_as_recorded": spent / 60,
                    "held_out_minutes_estimated_now": held / 60,
                    "forecast_minutes_measured_now": checks / 60,
                }
            )
    return rows


# --------------------------------------------------------------------------- command
def _csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def counts(rows: list[dict]) -> dict[str, dict]:
    """Labels of the contrasts by method and kind of event, and of the own levels."""
    out: dict[str, dict] = {}
    for method in METHODS:
        for events in ("replay", "omitted"):
            part = [r for r in rows if (r["method"], r["events"]) == (method, events)]
            own = [r["own_level_behaviour"] for r in part if r["own_level_behaviour"]]
            out[f"{method}, {events}"] = {
                "contrasts": len(part),
                **Counter(r["behaviour"] for r in part),
                "own level": dict(Counter(own)),
            }
    return out


def settings(out: Path) -> Settings:
    """The settings of a finished run, from its sealed plan."""

    def plain(value):
        return tuple(map(plain, value)) if isinstance(value, list) else value

    found = read_seal(out / "plan.json")["settings"]
    return Settings(**{k: plain(v) for k, v in found.items()})


def diagnose(
    packets: Path,
    out: Path,
    output: Path,
    halves: Path = folds.REGISTERED,
    timed: bool = True,
) -> dict:
    """Write all tables to a new folder and return the short summary."""
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"use a new folder: {output}")
    fixed, known = settings(out), run._halves(halves)
    found = [Finished(packets, out, known, p) for p in sorted(known)]
    found.sort(key=lambda f: list(SYSTEMS).index(f.system.key))
    scored: dict[str, list[dict]] = {m: [] for m in METHODS}
    for f in found:
        for method, rows in records(f).items():
            scored[method] += rows
    tables = {
        "behaviour": [r for f in found for r in behaviour(f)],
        "ranges": range_rows(scored),
        "errors": error_rows(scored),
        "objectives": [r for f in found for r in objective_rows(f, fixed)],
        "early": [r for f in found for r in early_rows(f, fixed)],
    }
    if timed:
        tables["time"] = [r for f in found for r in time_rows(f, fixed)]
    for name, rows in tables.items():
        if rows:
            _csv(output / f"{name}.csv", rows)
    summary = {
        "behaviour": counts(tables["behaviour"]),
        "errors": suite(tables["errors"]),
        "refined_objectives": winners(tables["objectives"]),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "suite.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--halves", type=Path, default=folds.REGISTERED)
    parser.add_argument("--without-time", action="store_true")
    args = parser.parse_args()
    places = (args.packets, args.run, args.output, args.halves)
    found = diagnose(*places, timed=not args.without_time)
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
