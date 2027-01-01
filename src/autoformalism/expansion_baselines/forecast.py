"""Freeze the models of a run, and forecast requested schedules with them.

``freeze`` writes one sealed file per entry and packet, and a list of all digests. An
entry is a method with a seed and a budget, for example ``pysr.s1.common``. It names its
language model if it has one. The list is what gets published before anybody draws a
schedule. It also names the program that forecasts, which is the one of the commit that
froze the models. ``forecast`` reads these files and a handout, and nothing else:
packets, declared starts, clocks and commanded inputs.

A model is run as what it is:

* equations, networks with hidden states, and programs of the present row are solved as
  differential equations with linear inputs between the knots, by RK45 and, if that
  fails, by Radau, both at a relative accuracy of 1e-9 and an absolute one of 1e-12;
* D3's and HDTwinGen's increments are added from sample to sample, as they were fitted;
* a program that reads the rows so far runs along the grid of its training runs, on
  these rows and copies of the present one, in a table as long as LLM-SR's own.

Every forecast is checked once more. A differential equation is solved again with
tolerances a hundred times wider, and if that differs, a hundred times narrower. One of
the two has to stay within 0.001 training standard deviations everywhere. The other
models have a fixed grid, so a repeat has to give exactly the same numbers.

A rollout that is not finite or takes more than 300 seconds, both solvers together, is
reported as failed. Nothing replaces it, and no value is clipped. A program along the
grid has four times as long, because of its long table.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from autoformalism.baselines.core import target_scales
from autoformalism.baselines.d3_rollout import NativeMap
from autoformalism.baselines.d3_rollout import predict as add_increments
from autoformalism.baselines.hybrid_networks import NetworkSpec
from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.data import Trajectory
from autoformalism.expansion_baselines import hidden, inputs, picks, processor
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
ACCURACY = 1e-3  # how far a more accurate solution may lie away, in training SDs
#: What the service's two interfaces say of an answer that reached its token limit.
CUT_OFF = ("length", "max_output_tokens")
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
    "program",
)
PROGRAM = "commit {}: python scripts/expansion_baselines.py forecast"


# ------------------------------------------------------------------------ frozen models
def freeze(
    task: picks.Task,
    output: Path,
    limit: float,
    budgets: Sequence[str] = picks.BUDGETS,
    commit: str = "",
) -> list[dict]:
    """Write the models of one search that are ready; one line for each budget.

    A model that was written before is kept if the same code read the same search with
    the same limit. Anything else belongs into a new folder and is refused here.
    """
    system, rows = inputs.load_inputs().packets[task.packet].system, []
    for budget in budgets:
        entry = task.entry(budget)
        path = output / entry / f"{task.packet}.json"
        binding = {
            "reader": commit,
            "budget_seconds": limit if budget == "common" else None,
            "search": picks.identity(task),
        }
        if path.is_file():
            there = read_seal(path)
            if changed := [k for k, v in binding.items() if there.get(k) != v]:
                raise ValueError(
                    f"{path} was written with another {' and '.join(changed)}; "
                    "freeze into a new folder"
                )
        else:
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
                    "language_model": task.model,
                    "seed": task.seed,
                    "budget": budget,
                    "packet": task.packet,
                    "system": system,
                    "cell": task.cell,
                    "status": pick.status,
                    "failure": pick.failure,
                    "remark": pick.remark,
                    "processor_seconds": pick.seconds,
                    "costs": pick.costs,
                    "choice": pick.choice,
                    "read_until": pick.cut,
                    "training_sd": training_sd(task),
                    "model": pick.model,
                    **binding,
                },
            )
        rows.append(listed(path))
    return rows


def training_sd(task: picks.Task) -> dict[str, float]:
    """Standard deviation of every output over all 16 training events."""
    cell = f"{task.packet}_all"
    return target_scales(load_cell(task.release, cell).dataset.train, task.outputs)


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
        "program": PROGRAM.format(value["reader"]),
    }


def effort(task: picks.Task) -> dict:
    """What one search used beside processor time: requests, answers, tokens, waiting.

    One request of LLM-SR brings four answers. An answer that was cut off is lost for
    the method, and no request is repeated because of it.
    """
    calls = [
        json.loads(line)
        for path in sorted(task.directory.rglob("llm_calls.jsonl"))
        if ".interrupted-" not in str(path)
        for line in path.read_text().splitlines()
    ]
    answered = [c for c in calls if c.get("event") == "llm_response"]
    ends = [reason for c in answered for reason in c.get("finish_reasons") or [""]]
    files = [p for p in task.directory.rglob("*") if p.is_file()]
    times = [p.stat().st_mtime for p in files] or [0.0]  # it may not have begun
    return {
        "method": task.method,
        "language_model": task.model or "",
        "packet": task.packet,
        "seed": task.seed,
        "requests": len(answered),
        "failed_requests": len(calls) - len(answered),
        "from_cache": sum(bool(c.get("cache_hit")) for c in answered),
        "answers": len(ends),
        "cut_off": sum(reason in CUT_OFF for reason in ends),
        "tokens": sum(
            (c.get("usage") or {}).get("total_tokens") or 0 for c in answered
        ),
        "hours_between_files": round((max(times) - min(times)) / 3600, 2),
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


def _settings(solver: str, factor: float = 1.0) -> FitConfig:
    return FitConfig(
        integration_method=solver,
        relative_tolerance=1e-9 * factor,
        absolute_tolerance=1e-12 * factor,
        allow_derivative_regression=False,
    )


def _curves(names: Sequence[str], table: np.ndarray) -> dict[str, np.ndarray]:
    return {name: np.asarray(table[:, i], float) for i, name in enumerate(names)}


def _checked(
    solve: Callable[[FitConfig, ProcessorDeadline], dict[str, np.ndarray] | str],
    sd: Mapping[str, float] | None,
    seconds: float,
) -> dict[str, np.ndarray] | str:
    """One run by the first solver that gets through, with a check of its accuracy.

    One allowance of processor time covers everything. Without ``sd`` nothing is
    checked. If the run has failed, the reason is returned.
    """
    deadline, reasons = ProcessorDeadline(seconds), []
    try:
        for solver in SOLVERS:
            found = solve(_settings(solver), deadline)
            if isinstance(found, str):
                reasons.append(f"{solver}: {found}")
                continue
            if sd is None:
                return found
            for factor in (100.0, 0.01):  # wide tolerances are quick, so they go first
                other = solve(_settings(solver, factor), deadline)
                if not isinstance(other, str):
                    far = max(np.max(np.abs(found[k] - other[k])) / sd[k] for k in sd)
                    if far <= ACCURACY:
                        return found
                    other = f"{far:.2g} SD away"
                reasons.append(f"{solver} at {factor:g} times the tolerance: {other}")
    except TimeoutError:
        reasons.append(f"over {seconds:g} s in all")
    return "; ".join(reasons)


def _solved(
    model: dict,
    runs: Sequence[Trajectory],
    seconds: float,
    sd: Mapping[str, float] | None,
) -> list:
    """Differential equations, solved run by run; a reason where that fails."""
    context = ValidationContext.model_validate(model["context"])
    system = picks.compiled(model["equations"], context)

    def one(run: Trajectory) -> dict[str, np.ndarray] | str:
        def solve(settings: FitConfig, deadline: ProcessorDeadline):
            done = simulate_trajectory(
                system,
                run,
                {},
                {},
                settings,
                reset_observed_states=False,
                deadline=deadline,
            )
            return dict(done.predictions) if done.success else str(done.message)

        return _checked(solve, sd, seconds)

    return [one(run) for run in runs]


def _on_the_training_grid(model: dict, runs: Sequence[Trajectory]) -> None:
    """Increments and programs mean the same only at the spacing they were fitted on."""
    for run in runs:
        steps = np.diff(run.time)
        if not np.allclose(steps, steps[0], rtol=1e-6, atol=0.0) or not same_step(
            float(np.mean(steps)), model["step"]
        ):
            raise ValueError(f"{run.trajectory_id} is not on the grid of the training")


def _added(
    model: dict, runs: Sequence[Trajectory], seconds: float, sd: object = None
) -> list:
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


def _ran(
    model: dict,
    runs: Sequence[Trajectory],
    seconds: float,
    sd: Mapping[str, float] | None,
) -> list:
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

    def one(run: Trajectory) -> dict[str, np.ndarray] | str:
        # The freeze has compared every training row alone with the whole table. The
        # solver wants rows for the same check, so it gets the declared start.
        start = trajectory_rows(run, channels, targets)[:1]

        def solve(settings: FitConfig, deadline: ProcessorDeadline):
            left = deadline.left()
            if left <= 0:
                raise TimeoutError
            before = processor.used()
            alone, replies = program_solutions(
                programs,
                channels,
                targets,
                (run,),
                start,
                seconds=left,
                settings=settings,
            )
            deadline.spend(processor.used() - before)
            if replies is None:
                errors = [str(a["error"]) for a in alone if a["error"]]
                return f"it does not run at the start: {'; '.join(errors)}"
            return read(replies)[0]

        return _checked(solve, sd, seconds)

    return [one(run) for run in runs]


def _with_hidden_states(
    model: dict,
    runs: Sequence[Trajectory],
    seconds: float,
    sd: Mapping[str, float] | None,
) -> list:
    """The SINDy autoencoder and the latent ODE, solved run by run."""
    system = hidden.HiddenModel(model)

    def one(run: Trajectory) -> dict[str, np.ndarray] | str:
        def solve(settings: FitConfig, deadline: ProcessorDeadline):
            return hidden.solve(system, run, settings, deadline)

        return _checked(solve, sd, seconds)

    return [one(run) for run in runs]


def _same(first: dict | str, second: dict | str) -> bool:
    if isinstance(first, str) or isinstance(second, str):
        return isinstance(first, str) and isinstance(second, str)
    return all(np.array_equal(first[k], second[k], equal_nan=True) for k in first)


def rollouts(
    model: dict,
    runs: Sequence[Trajectory],
    seconds: float = SECONDS,
    sd: Mapping[str, float] | None = None,
) -> list[dict[str, np.ndarray] | str]:
    """Every run as curves by output, or the reason why there are none.

    With ``sd``, the scale of every output, each of them is checked.
    """
    run_them = {
        "equations": _solved,
        "hidden_states": _with_hidden_states,
        "increments": _added,
        "programs": _ran,
    }[model["kind"]]
    solved = model["kind"] in ("equations", "hidden_states")
    solved = solved or model.get("reads_only_the_present")
    try:
        found = run_them(model, runs, seconds, sd)
        if sd is not None and not solved:
            again = run_them(model, runs, seconds, sd)
            found = [
                first if _same(first, second) else "a repeat gives other numbers"
                for first, second in zip(found, again, strict=True)
            ]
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
        found = rollouts(record["model"], runs, sd=record["training_sd"])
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
    entry = task.entry("published")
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
    found = rollouts(record["model"], runs)
    if any(isinstance(curves, str) for curves in found):
        return float("inf")
    return mean_error(found, runs, scales)


def mean_error(
    found: Sequence[Mapping], runs: Sequence[Trajectory], scales: Mapping[str, float]
) -> float:
    """Mean over runs and outputs of the squared error over the variance."""
    return float(
        np.mean(
            [
                np.mean(((curves[k] - run.targets[k]) / s) ** 2)
                for run, curves in zip(runs, found, strict=True)
                for k, s in scales.items()
            ]
        )
    )
