"""Freeze the models of a run, and forecast requested schedules with them.

``freeze`` writes one sealed file per entry and packet, and a list of all digests. An
entry is a method with a seed and a budget, for example ``pysr.s1.common``. The list is
what gets published before anybody locks a schedule. ``forecast`` reads these files and
a handout, and nothing else: packets, declared starts, clocks and commanded inputs.

A model is run as what it is:

* equations, and programs of the present row, are solved as differential equations with
  linear inputs between the knots, by RK45 and, if that fails, by Radau, both at a
  relative accuracy of 1e-9 and an absolute one of 1e-12;
* D3's and HDTwinGen's increments are added from sample to sample, as they were fitted;
* a program that reads the rows so far runs along the grid of its training runs, on
  these rows and copies of the present one, in a table as long as LLM-SR's own.

A rollout that is not finite or takes more than 300 seconds is reported as failed.
Nothing replaces it, and no value is clipped. A program along the grid has four times as
long, because of its long table.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from autoformalism.baselines.core import target_scales
from autoformalism.baselines.d3_rollout import NativeMap
from autoformalism.baselines.d3_rollout import predict as add_increments
from autoformalism.baselines.hybrid_networks import NetworkSpec
from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.data import Trajectory
from autoformalism.expansion_baselines import inputs, picks
from autoformalism.expressions import ValidationContext
from autoformalism.fitting import FitConfig, simulate_trajectory
from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.fitting.simulation import ProcessorDeadline
from autoformalism.rebuttal.llm_sr_programs import (
    ProgramRefused,
    check_program,
    program_rollouts,
    program_solutions,
    same_step,
    trajectory_rows,
)
from autoformalism.rebuttal.phase_c_baselines import load_cell
from autoformalism.schemas import CandidateModel

FORMAT = "expansion-forecast-1"  # the benchmark's submission format
SECONDS = 300.0
SOLVERS = ("RK45", "Radau")
LISTED = (
    "entry",
    "packet",
    "system",
    "status",
    "kind",
    "processor_minutes",
    "read_until",
    "failure",
    "remark",
    "sha256",
)


# ------------------------------------------------------------------------ frozen models
def freeze(
    task: picks.Task,
    output: Path,
    limit: float,
    budgets: Sequence[str] = picks.BUDGETS,
    commit: str = "",
) -> list[dict]:
    """Write the models of one search that are ready; one line for each budget.

    A model that was written before is kept. Reading a search at a budget includes a
    measured time, so a second reading could stop one step earlier or later.
    """
    system, rows = inputs.load_inputs().packets[task.packet].system, []
    for budget in budgets:
        entry = f"{task.method}.s{task.seed}.{budget}"
        path = output / entry / f"{task.packet}.json"
        if not path.is_file():
            pick = (
                picks.common(task, limit)
                if budget == "common"
                else picks.published(task)
            )
            if pick.status == "unfinished":
                found = {"entry": entry, "packet": task.packet, "system": system}
                rows.append(dict.fromkeys(LISTED, "") | found | {"status": pick.status})
                continue
            seal(
                path,
                {
                    "protocol": picks.PROTOCOL,
                    "entry": entry,
                    "method": task.method,
                    "seed": task.seed,
                    "budget": budget,
                    "budget_seconds": limit if budget == "common" else None,
                    "packet": task.packet,
                    "system": system,
                    "cell": task.cell,
                    "status": pick.status,
                    "failure": pick.failure,
                    "remark": pick.remark,
                    "processor_seconds": pick.seconds,
                    "read_until": pick.cut,
                    "model": pick.model,
                    "commit": commit,
                },
            )
        rows.append(listed(path))
    return rows


def listed(path: Path) -> dict:
    """The line of one frozen model in the published list."""
    value = read_seal(path)
    return {
        "entry": value["entry"],
        "packet": value["packet"],
        "system": value["system"],
        "status": value["status"],
        "kind": (value["model"] or {}).get("kind", ""),
        "processor_minutes": f"{value['processor_seconds'] / 60:.1f}",
        "read_until": json.dumps(value["read_until"]) if value["read_until"] else "end",
        "failure": value["failure"] or "",
        "remark": value["remark"],
        "sha256": content_sha256(value),
    }


def as_csv(rows: Sequence[Mapping]) -> str:
    """The list of models as text."""
    stream = io.StringIO()
    writer = csv.DictWriter(stream, LISTED, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


# --------------------------------------------------------------------------- forecasts
def trajectory(name: str, schedule: Mapping) -> Trajectory:
    """A requested run. Outputs hold the declared start and nothing after it."""
    time = np.asarray(schedule["time"], dtype=float)

    def started(value: float) -> np.ndarray:
        return np.r_[float(value), np.full(len(time) - 1, np.nan)]

    return Trajectory(
        trajectory_id=name,
        time=time,
        targets={k: started(v) for k, v in schedule["initial"].items()},
        auxiliaries={
            k: np.asarray(v, dtype=float) for k, v in schedule["auxiliaries"].items()
        },
        external_inputs={
            k: np.asarray(v, dtype=float) for k, v in schedule["inputs"].items()
        },
        fixed_covariates=dict(schedule["covariates"]),
        derivatives={},
    )


def _settings(solver: str) -> FitConfig:
    return FitConfig(
        integration_method=solver,
        relative_tolerance=1e-9,
        absolute_tolerance=1e-12,
        allow_derivative_regression=False,
    )


def _curves(names: Sequence[str], table: np.ndarray) -> dict[str, np.ndarray]:
    return {name: np.asarray(table[:, i], float) for i, name in enumerate(names)}


def _solved(model: dict, runs: Sequence[Trajectory], seconds: float) -> list:
    """Differential equations, solved run by run; a reason where that fails."""
    context = ValidationContext.model_validate(model["context"])
    system, found = picks.compiled(model["equations"], context), []
    for run in runs:
        reasons = []
        for solver in SOLVERS:
            try:
                done = simulate_trajectory(
                    system,
                    run,
                    {},
                    {},
                    _settings(solver),
                    reset_observed_states=False,
                    deadline=ProcessorDeadline(seconds),
                )
            except TimeoutError:
                reasons.append(f"{solver}: over {seconds:g} s")
                continue
            if done.success:
                found.append(dict(done.predictions))
                break
            reasons.append(f"{solver}: {done.message}")
        else:
            found.append("; ".join(reasons))
    return found


def _on_the_training_grid(model: dict, runs: Sequence[Trajectory]) -> None:
    """Increments and programs mean the same only at the spacing they were fitted on."""
    for run in runs:
        steps = np.diff(run.time)
        if not np.allclose(steps, steps[0], rtol=1e-6, atol=0.0) or not same_step(
            float(np.mean(steps)), model["step"]
        ):
            raise ValueError(f"{run.trajectory_id} is not on the grid of the training")


def _added(model: dict, runs: Sequence[Trajectory], seconds: float) -> list:
    """D3's and HDTwinGen's changes from one sample to the next, added up."""
    _on_the_training_grid(model, runs)
    context = ValidationContext.model_validate(model["context"])
    system = NativeMap.build(
        CandidateModel.model_validate(model["candidate"]),
        model["parameters"],
        (*context.targets, *context.auxiliaries),
        (*context.external_inputs, *context.fixed_covariates),
        networks=tuple(NetworkSpec.model_validate(n) for n in model["networks"]),
        network_weights=model["network_weights"],
    )
    found = []
    for run in runs:
        try:
            table = add_increments(system, run, teacher_forced=False, seconds=seconds)
            curves = _curves(system.states, table)
            found.append({k: curves[k] for k in context.targets})
        except (ArithmeticError, ValueError, TimeoutError) as error:
            found.append(f"{type(error).__name__}: {error}")
    return found


def _ran(model: dict, runs: Sequence[Trajectory], seconds: float) -> list:
    """LLM-SR's programs: solved if they read only the present row, else stepped."""
    context = ValidationContext.model_validate(model["context"])
    targets, channels = context.targets, model["channels"]
    programs = {
        k: (check_program(p["function"], tuple(p["variables"])), p["parameters"])
        for k, p in model["programs"].items()
    }

    def read(replies: list[dict]) -> list:
        return [
            _curves(targets, np.asarray(r["predictions"], float))
            if r["ok"]
            else f"row {r['row']}: {r['reason']}"
            for r in replies
        ]

    if not model["reads_only_the_present"]:
        _on_the_training_grid(model, runs)
        return read(
            program_rollouts(
                programs,
                channels,
                targets,
                runs,
                step=model["step"],
                seconds=4 * seconds,
                table_rows=model["table_rows"],
            )
        )
    found = []
    for run in runs:
        # The freeze has compared every training row alone with the whole table. The
        # solver wants rows for the same check, so it gets the declared start.
        start, reasons = trajectory_rows(run, channels, targets)[:1], []
        for solver in SOLVERS:
            alone, replies = program_solutions(
                programs,
                channels,
                targets,
                (run,),
                start,
                seconds=seconds,
                settings=_settings(solver),
            )
            if replies is None:
                errors = [str(a["error"]) for a in alone if a["error"]]
                reasons = [f"it does not run at the start: {'; '.join(errors)}"]
                break
            (result,) = read(replies)
            if not isinstance(result, str):
                break
            reasons.append(f"{solver}: {result}")
        else:
            result = "; ".join(reasons)
        found.append(reasons[0] if replies is None else result)
    return found


def rollouts(
    model: dict, runs: Sequence[Trajectory], seconds: float = SECONDS
) -> list[dict[str, np.ndarray] | str]:
    """Every run as curves by output, or the reason why there are none."""
    kinds = {"equations": _solved, "increments": _added, "programs": _ran}
    try:
        found = kinds[model["kind"]](model, runs, seconds)
    except ProgramRefused as error:  # the worker as a whole
        found = [f"the program was refused: {error}"] * len(runs)
    return [
        "a value is not finite"
        if isinstance(f, dict) and not all(np.isfinite(y).all() for y in f.values())
        else f
        for f in found
    ]


def answer(record: dict, request: dict) -> dict:
    """The submission of one entry for one packet."""
    if record["packet"] != request["packet"]:
        raise ValueError("the request asks for another packet than the model")
    slots = {r["slot"]: r["schedule"] for r in request["batch"]}
    if record["status"] == "ready":
        runs = [trajectory(name, schedule) for name, schedule in slots.items()]
        found = rollouts(record["model"], runs)
    else:
        found = [f"the method found no model: {record['failure']}"] * len(slots)
    events = {}
    for (name, schedule), curves in zip(slots.items(), found, strict=True):
        events[name] = (
            {"failed": curves}
            if isinstance(curves, str)
            else {
                "time": list(schedule["time"]),
                "targets": {k: y.tolist() for k, y in curves.items()},
            }
        )
    return {
        "format": FORMAT,
        "packet": record["packet"],
        "method": record["entry"],
        "events": events,
    }


def answer_all(models: Path, handout: Path, output: Path) -> list[dict]:
    """One submission per entry and packet of a handout; what fails says why."""
    requests = {p.stem: read_seal(p) for p in (handout / "requests").glob("*.json")}
    if not requests:
        raise ValueError(f"{handout} holds no requests")
    rows = []
    for folder in sorted(p for p in models.iterdir() if p.is_dir()):
        for packet, request in sorted(requests.items()):
            path = folder / f"{packet}.json"
            if not path.is_file():
                raise ValueError(f"{folder.name} has no model for {packet}")
            document = answer(read_seal(path), request)
            target = output / folder.name / f"{packet}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(document, allow_nan=False) + "\n"
            if target.exists() and target.read_text() != text:
                raise ValueError(f"{target} exists and differs")
            target.write_text(text)
            failed = sum("failed" in e for e in document["events"].values())
            rows.append(
                {
                    "entry": folder.name,
                    "packet": packet,
                    "requested": len(document["events"]),
                    "failed": failed,
                }
            )
    return rows


# ------------------------------------------------------------- a check on training runs
def compare(task: picks.Task, models: Path) -> dict:
    """A final model run by this module, beside the error its campaign wrote down.

    Both are on the four held-out training runs. This finds a model that was read or
    is run differently from the way its method meant it.
    """
    entry = f"{task.method}.s{task.seed}.published"
    path = models / entry / f"{task.packet}.json"
    line = {"entry": entry, "packet": task.packet}
    record = read_seal(path) if path.is_file() else {"status": "unfinished"}
    if record["status"] != "ready":
        return line | {"status": record["status"]}
    if task.method in picks.LLM_SR and not picks.same_samples(task, record["model"]):
        return line | {"status": "another program than in the campaign"}
    data = load_cell(task.release, task.cell).dataset
    found = replay_error(
        record, data.validation.trajectories, target_scales(data.train, task.outputs)
    )
    wrote = picks.recorded_error(task)  # None if a rollout failed in the campaign
    if wrote is None and "table_rows" in record["model"] and np.isfinite(found):
        # The campaign hands a program the rows so far only, which can be too few.
        return line | {"status": "runs here, stopped in the campaign"}
    same = np.isclose(found, np.inf if wrote is None else wrote, rtol=1e-3, atol=1e-9)
    line["status"] = "same" if same else "DIFFERENT"
    return line | {"campaign": wrote, "forecast": found if np.isfinite(found) else None}


def replay_error(record: dict, runs: Sequence[Trajectory], scales: dict) -> float:
    """Mean over runs and outputs of the squared error over the variance.

    Infinite if a rollout fails.
    """
    errors = []
    for run, found in zip(runs, rollouts(record["model"], runs), strict=True):
        if isinstance(found, str):
            return float("inf")
        errors += [
            np.mean(((found[k] - run.targets[k]) / s) ** 2) for k, s in scales.items()
        ]
    return float(np.mean(errors))
