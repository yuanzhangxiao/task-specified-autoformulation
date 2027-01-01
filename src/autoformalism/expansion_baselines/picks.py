"""The model that every finished search hands over, for both tables.

A run is a folder with one campaign per method. Every campaign keeps its own files
and its own rule for choosing a model. This module only reads them. For a method, a
packet and a seed there are two models:

* ``published``: the method's own choice at the end of its published search. LLM-SR
  keeps its best program that can be computed in a forecast (``samples``);
* ``common``: the choice the same method would have made with the common budget. If the
  whole search stayed inside the budget, this is the same model. Otherwise it is the
  latest state of the search that fits into the budget together with the finishing step
  that turns it into a model. Settings, order of work and rule stay untouched.

A pick is ``ready`` with a model, ``failed`` if the method itself found none, or
``unfinished``. It says what the search and the finishing step cost, and what was done
twice and is not charged. Anything else, such as an error of the program around a
method, is raised for a person to look at. It is never booked as the method's failure.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from autoformalism.baselines.d3_upstream import replay
from autoformalism.data import SplitName
from autoformalism.expansion_baselines import inputs, processor, samples
from autoformalism.expressions import (
    ModelValidationError,
    ValidationContext,
    baseline_validator,
    compile_candidate,
)
from autoformalism.fitting.models import FitConfig
from autoformalism.rebuttal import llm_ode_driver, llm_sr_campaign, llm_sr_driver
from autoformalism.rebuttal import phase_c_classical_vm as classical
from autoformalism.rebuttal.final_evaluation_adapters import equation_candidate
from autoformalism.rebuttal.llm_sr_programs import (
    ProgramRefused,
    check_program,
    observation_step,
    program_solutions,
)
from autoformalism.rebuttal.phase_c_baselines import load_cell
from autoformalism.rebuttal.prefit_replay import sealed_read

PROTOCOL = "expansion-baseline-model-1"
CLASSICAL = ("sindy", "pysr")
D3_FAMILY = ("d3", "hdtwingen")
LLM_ODE = ("llm_ode", "llm_ode_published_prompt")
LLM_SR = ("llm_sr", "llm_sr_expression")
HIDDEN = ("sindy_autoencoder", "latent_ode")  # the two with hidden states
METHODS = ("sindy", "spec_sindy", "pysr", *D3_FAMILY, *LLM_ODE, *LLM_SR, *HIDDEN)
BUDGETS = ("common", "published")
#: Outcomes in which a method itself found no model.
NO_SUPPORT = (
    "no SINDy support passed safe validation rollout",
    "no PySR equation combination passed safe validation rollout",
)
NO_MODEL = frozenset({"rollout_failed", "inexpressible", "no_candidates"})
#: What LLM-ODE's campaign says if its search ran to the end and has no candidate.
EMPTY_FRONTIER = "a target produced an empty Pareto frontier"
#: Errors of the service that D3's loop books as a generation without a model.
SERVICE_ERRORS = ("LLMProviderError", "vLLM returned invalid JSON")


class NeedsAttention(RuntimeError):
    """An outcome that is not the method's and that nobody may book as such."""


class NeedsRun(RuntimeError):
    """A search that cannot be read at the budget and has to be run with a limit."""


@dataclass(frozen=True)
class Task:
    """One search: a method on the runs of one packet with one seed."""

    method: str
    root: Path
    index: int
    cell: str
    seed: int
    outputs: tuple[str, ...]
    release: Path
    directory: Path
    model: str | None = None  # the language model, None for a method without one

    @property
    def packet(self) -> str:
        return inputs.packet_of(self.cell)

    def entry(self, budget: str) -> str:
        """The name in all tables, such as ``pysr.s1.common``.

        A method with a language model names it as well.
        """
        method = f"{self.method}.{self.model}" if self.model else self.method
        return f"{method}.s{self.seed}.{budget}"


@dataclass(frozen=True)
class Pick:
    """A model with the processor seconds that led to it, or why there is none."""

    status: str
    seconds: float | None
    model: dict | None = None
    failure: str | None = None
    cut: dict | None = None  # how far the search was read, None for its end
    remark: str = ""  # what a reader of the results has to know about the model
    costs: dict | None = None  # the parts of the seconds, and what is not charged
    choice: dict | None = None  # how LLM-SR's program was chosen, for every output


# ---------------------------------------------------------------------- tasks of a run
def tasks(run: Path, method: str, release: Path) -> list[Task]:
    """Every search of one method, in the order of its frozen plan."""
    root, model = run / method, None
    if method in CLASSICAL:
        lines = (root / "frozen" / "task_plan.jsonl").read_text().splitlines()
        found = [classical.load_task(root, i) for i in range(len(lines))]
        rows = [(t.task_index, t.benchmark_id, t.repetition) for t in found]
        folders = [classical.run_directory(root, t) for t in found]
    else:
        plan = sealed_read(root / "plan.json")
        rows = [(r["index"], r["benchmark_id"], r["repetition"]) for r in plan["rows"]]
        folders = [root / "results" / str(index) for index, _, _ in rows]
        model = plan["plan"].get("model")
    outputs = {c: load_cell(release, c).context.targets for _, c, _ in rows}
    return [
        Task(method, root, index, cell, seed, outputs[cell], release, folder, model)
        for (index, cell, seed), folder in zip(rows, folders, strict=True)
    ]


# ---------------------------------------------------------------------- kinds of models
def compiled(equations: dict[str, str], context: ValidationContext):
    """Equations in the grammar that every external baseline is read with."""
    candidate = equation_candidate("external", dict(equations), context)
    return compile_candidate(candidate, context, validator=baseline_validator())


def _equations(equations: dict[str, str], context: ValidationContext) -> dict:
    """Rates of change as equations of the present values."""
    return {
        "kind": "equations",
        "equations": dict(equations),
        "context": context.model_dump(mode="json"),
    }


def _increments(payload: dict, context: ValidationContext, step: float) -> dict:
    """Changes from one sample to the next, as D3 and HDTwinGen fit them."""
    return {
        "kind": "increments",
        "candidate": payload["candidate"],
        "parameters": payload["parameters"],
        "networks": list(payload.get("networks") or ()),
        "network_weights": payload.get("network_weights") or {},
        "step": step,
        "context": context.model_dump(mode="json"),
    }


def _programs(
    records: dict[str, dict],
    table: samples.Table,
    context: ValidationContext,
    step: float,
) -> dict:
    """Programs of LLM-SR, which can read the rows of a run so far.

    A program that gives every training row the same rate alone as within the table
    is a differential equation and is solved as one. The others run along the grid, on
    the rows so far and copies of the present one, in a table as long as LLM-SR's.
    """
    found = {
        k: (check_program(r["function"], tuple(r["variables"])), r["parameters"])
        for k, r in records.items()
    }
    try:
        _, solved = program_solutions(
            found,
            table.channels,
            context.targets,
            (),
            table.values,
            seconds=1.0,
            settings=FitConfig(),
        )
    except ProgramRefused:
        solved = None
    return {
        "kind": "programs",
        "programs": {
            k: {n: r[n] for n in ("function", "variables", "parameters")}
            for k, r in records.items()
        },
        "channels": list(table.channels),
        "step": step,
        "table_rows": len(table.values),
        "reads_only_the_present": solved is not None,
        "context": context.model_dump(mode="json"),
    }


def _ready(model: dict | Pick, seconds: float, cut: dict | None = None) -> Pick:
    if isinstance(model, Pick):
        return replace(model, seconds=seconds, cut=cut)
    return Pick("ready", seconds, model, cut=cut)


# ----------------------------------------------------------------- at the published end
def published(task: Task) -> Pick:
    """The method's own choice at the end of its search."""
    read = {
        **dict.fromkeys(CLASSICAL, _classical),
        "spec_sindy": _spec_sindy,
        **dict.fromkeys(D3_FAMILY, _d3),
        **dict.fromkeys(LLM_ODE, _llm_ode),
        **dict.fromkeys(LLM_SR, _llm_sr),
        **dict.fromkeys(HIDDEN, _hidden),
    }
    pick = read[task.method](task)
    if pick.seconds is None or pick.costs is not None:
        return pick
    log = processor.read(task.directory / "processor.jsonl")
    return replace(pick, costs=_stages(log))


def _stages(log: Sequence[dict]) -> dict[str, float]:
    """The seconds of a time log by the kind of work."""
    found: dict[str, float] = {}
    for line in log:
        stage = line.get("stage", "search")
        found[stage] = found.get(stage, 0.0) + line["seconds"]
    return found


def _context(task: Task) -> ValidationContext:
    return load_cell(task.release, task.cell).context


def _seconds(task: Task) -> float:
    return processor.total(task.directory / "processor.jsonl")


def _classical(task: Task) -> Pick:
    path = task.directory / "run_status.json"
    if not path.is_file():
        return Pick("unfinished", None)
    status = json.loads(path.read_text())
    if status["status"] == "complete":
        result = json.loads((task.directory / "result.json").read_text())
        return _ready(_equations(result["equations"], _context(task)), _seconds(task))
    if status["status"] == "failed" and any(n in status["error"] for n in NO_SUPPORT):
        return Pick("failed", _seconds(task), failure=status["error"][:500])
    raise NeedsAttention(f"{task.directory}: {status['status']}: {status['error']}")


def _sealed_result(task: Task) -> dict | None:
    path = task.directory / "result.json"
    return sealed_read(path) if path.is_file() else None


def _spec_sindy(task: Task) -> Pick:
    result = _sealed_result(task)
    if result is None:
        return Pick("unfinished", None)
    remark = (
        "the reply with the designed terms could not be read, so this is plain SINDy"
        if result["design_reply_error"]
        else ""
    )
    if result["status"] == "complete":
        model = _equations(result["equations"], _context(task))
        return replace(_ready(model, _seconds(task)), remark=remark)
    if result["status"] == "rollout_failed":
        why = result["error"][:500]
        return Pick("failed", _seconds(task), failure=why, remark=remark)
    raise NeedsAttention(f"{task.directory}: {result['status']}: {result['error']}")


def _hidden(task: Task) -> Pick:
    result = _sealed_result(task)
    if result is None:
        return Pick("unfinished", None)
    if result["status"] == "complete":
        return _ready(result["model"], _seconds(task))
    return Pick("failed", _seconds(task), failure=result["error"])


def _step(task: Task) -> float:
    return observation_step(load_cell(task.release, task.cell).dataset.train)


def _records(task: Task) -> list[dict]:
    """The generations of D3 or HDTwinGen so far."""
    path = task.directory / "d3_checkpoint.json"
    return json.loads(path.read_text())["records"] if path.is_file() else []


def _d3(task: Task) -> Pick:
    result = _sealed_result(task)
    if result is None:
        return Pick("unfinished", None)
    if result["status"] in ("complete", "rollout_failed"):  # the latter has a model too
        chosen = sealed_read(task.directory / "native-selection.json")["selection"]
        model = _increments(chosen["selection_payload"], _context(task), _step(task))
        errors = [r["error"] or "" for r in _records(task)]
        lost = sum(any(name in e for name in SERVICE_ERRORS) for e in errors)
        remark = (
            f"{lost} generations were lost to errors of the service" if lost else ""
        )
        return replace(_ready(model, _seconds(task)), remark=remark)
    error = result.get("error") or ""
    if "produced no valid fitted candidates" in error and not any(
        name in error for name in SERVICE_ERRORS
    ):
        return Pick("failed", _seconds(task), failure=error[:500])
    raise NeedsAttention(f"{task.directory}: {result['status']}: {error}")


def _llm_ode(task: Task) -> Pick:
    result = _sealed_result(task)
    if result is None or result["status"] == "endpoint_unavailable":
        return Pick("unfinished", None)
    if fault := stopped_by(result):
        raise NeedsAttention(f"{task.directory}: the search was stopped by {fault}")
    if result["status"] == "complete":
        return _ready(_equations(result["equations"], _context(task)), _seconds(task))
    if result["status"] in NO_MODEL:
        return Pick("failed", _seconds(task), failure=result["error"][:500])
    raise NeedsAttention(f"{task.directory}: {result['status']}: {result['error']}")


def stopped_by(result: dict) -> str | None:
    """The error that ended LLM-ODE's search before its last iteration, if one did.

    Its driver keeps what the search had found until then, so the result looks like
    any other. A full disk or a broken reply of the service is not the method's doing.
    """
    fault = result.get("accounting", {}).get("search_error")
    if fault is None and result["status"] == "no_candidates":
        fault = None if result["error"] == EMPTY_FRONTIER else result["error"]
    return fault


def _llm_sr(task: Task) -> Pick:
    """LLM-SR's best program that can be computed in a forecast (``samples``)."""
    result = _sealed_result(task)
    if result is None or result["status"] == "endpoint_unavailable":
        return Pick("unfinished", None)
    return _with_search(
        _best_programs(task, dict.fromkeys(task.outputs)),
        {k: _spent(task, k) for k in task.outputs},
    )


def same_samples(task: Task, model: dict) -> bool:
    """Whether a model of LLM-SR consists of the samples that its campaign rolled out.

    The campaign takes the best sample of all, also if it cannot be computed in a
    forecast, so its error can belong to another model.
    """
    result = json.loads((task.directory / "result.json").read_text())
    chosen = result.get("selected_samples") or {}
    return {k: v["sample_order"] for k, v in chosen.items()} == model["samples"]


def identity(task: Task) -> dict[str, str | int]:
    """What says which search was read: its frozen plan, its place and its time logs."""
    if task.method in CLASSICAL:
        plan = task.root / "frozen" / "task_plan.jsonl"
    else:
        plan = task.root / "plan.json"
    logs = hashlib.sha256()
    for path in sorted(task.directory.rglob("processor.jsonl")):
        if ".interrupted-" not in str(path):
            logs.update(path.read_bytes())
    return {
        "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
        "index": task.index,
        "time_logs_sha256": logs.hexdigest(),
    }


def recorded_error(task: Task) -> float | None:
    """The error on the four held-out runs that the campaign itself wrote down.

    It comes from the campaign's own rollout of its final model, so it can be compared
    with the same model run by the forecast code.
    """
    result = json.loads((task.directory / "result.json").read_text())
    if task.method in D3_FAMILY:
        return (
            result.get("evaluation", {})
            .get("phase_b_rollout", {})
            .get("normalized_mse")
        )
    if task.method in (*LLM_ODE, *LLM_SR):
        return result.get("development_rollout_error")
    return result.get("validation_normalized_mse")


# ----------------------------------------------------------------- at the common budget
def common(task: Task, limit: float) -> Pick:
    """The choice of the same search with ``limit`` processor seconds on this machine.

    A search can be read as soon as its log has passed the limit, before it ends.
    """
    whole = published(task)
    if (
        whole.seconds is not None
        and whole.seconds <= limit
        and all(spent <= limit / _shares(task) for spent in _parts(task))
    ):
        return whole
    if whole.status == "unfinished" and not _passed(task, limit):
        return whole
    read: Callable[[Task, float], Pick] = {
        "sindy": _tried,
        "spec_sindy": _tried,
        "pysr": _tried,
        **dict.fromkeys(HIDDEN, _tried),
        **dict.fromkeys(D3_FAMILY, _generations),
        **dict.fromkeys(LLM_ODE, _iterations),
        **dict.fromkeys(LLM_SR, _samples),
    }[task.method]
    found = read(task, limit)
    # What LLM-SR passed over is said for each moment, all else for the whole search.
    return found if task.method in LLM_SR else replace(found, remark=whole.remark)


def _shares(task: Task) -> int:
    """LLM-SR searches every output on its own, each with an equal share of a limit."""
    return len(task.outputs) if task.method in LLM_SR else 1


def _parts(task: Task) -> list[float]:
    """The seconds of the searches that have a share of their own."""
    if task.method in LLM_SR:
        return [_spent(task, k) for k in task.outputs]
    return [_seconds(task)]


def _passed(task: Task, limit: float) -> bool:
    """Whether a search that still runs has used up its budget."""
    if task.method not in LLM_SR:
        return _seconds(task) > limit
    share = limit / _shares(task)
    return all(
        (_search(task, k) / llm_sr_driver.SEARCH_RECORD).is_file()
        or _spent(task, k) > share
        for k in task.outputs
    )


def _inside(lines: list[dict], limit: float) -> tuple[int, float]:
    """How many leading lines of a log end inside the limit, and their seconds."""
    count, spent = 0, 0.0
    for line in lines:
        if spent + line["seconds"] > limit:
            break
        count, spent = count + 1, spent + line["seconds"]
    return count, spent


@dataclass(frozen=True)
class State:
    """A moment of a search: what it had done by then, and its seconds."""

    done: Any
    seconds: float


def latest(
    limit: float, states: Sequence[State], finish: Callable[[Any], Pick]
) -> tuple[Any, Pick]:
    """The latest state that fits into the limit together with its finishing step.

    The finishing step turns a state into a model. What it takes is known only once it
    is done, and it can take longer for an earlier state. So the states are tried one by
    one from the latest, and none is left out. ``finish`` returns the model with the
    seconds of that step.
    """
    for state in reversed(states):
        if state.seconds > limit:
            continue
        found = finish(state.done)
        if state.seconds + found.seconds <= limit:
            return state.done, found
    return None, Pick("failed", 0.0, failure="no model inside the budget")


def _tried(task: Task, limit: float) -> Pick:
    """The best of the models that were judged inside the limit.

    These are SINDy's thresholds, PySR's candidates or the networks with hidden states.
    """
    log = processor.read(task.directory / "processor.jsonl")
    count, seconds = _inside(log, limit)
    if any(line["stage"] == "search" for line in log[count:]):
        raise NeedsRun(f"{task.directory}: the search itself is longer than the limit")
    judged = sum(line["stage"] == "selection" for line in log[:count])
    lines = (task.directory / "tried.jsonl").read_text().splitlines()[:judged]
    good = [t for t in map(json.loads, lines) if t["validation_nmse"] is not None]
    cut, costs = {"models_judged": judged}, _stages(log[:count])
    if not good:
        why = "no model inside the budget"
        return Pick("failed", seconds, failure=why, cut=cut, costs=costs)

    def rank(t: dict) -> tuple:  # the methods' own order, ties included
        written = [*t.get("equations", {}).values()]
        return t["validation_nmse"], -t.get("threshold", 0), written

    best = min(good, key=rank)
    model = best.get("model") or _equations(best["equations"], _context(task))
    return replace(_ready(model, seconds, cut), costs=costs)


def _generations(task: Task, limit: float) -> Pick:
    """D3's and HDTwinGen's best model after the generations inside the limit."""
    log = processor.read(task.directory / "processor.jsonl")
    lines, seconds = _inside(log, limit)
    # A search that was stopped between its checkpoint and its log lacks one line.
    count = log[lines - 1]["generation"] + 1 if lines else 0
    keep = sealed_read(task.root / "plan.json")["plan"]["keep_top_samples"]
    models, _, _ = replay(_records(task)[:count], keep)
    cut, costs = {"generations": count}, _stages(log[:lines])
    if not models:
        why = "no model inside the budget"
        return Pick("failed", seconds, failure=why, cut=cut, costs=costs)
    best = models[0]
    payload = {
        "candidate": best["candidate"],
        "parameters": best["parameters"],
        "networks": best["reply"].get("networks"),
        "network_weights": best.get("network_weights"),
    }
    found = _ready(_increments(payload, _context(task), _step(task)), seconds, cut)
    return replace(found, costs=costs)


def _iterations(task: Task, limit: float) -> Pick:
    """LLM-ODE's choice from the frontiers after the iterations inside the limit."""
    cell, names = load_cell(task.release, task.cell), task.outputs
    plan = sealed_read(task.root / "plan.json")
    row = plan["rows"][task.index]
    log = [
        line
        for line in processor.read(task.directory / "processor.jsonl")
        if line["stage"] == "search"
    ]
    frontiers = {
        name: [
            json.loads(line)
            for line in (task.directory / f"{name}.complexity_pf.jsonl").open()
        ]
        for name in task.outputs
    }

    states, spent = [], 0.0
    for number in range(1, len(log) // len(names) + 1):
        spent += sum(
            x["seconds"] for x in log[(number - 1) * len(names) :][: len(names)]
        )
        states.append(State(number, spent))

    def front(name: str, iteration: int) -> tuple[str, ...]:
        """One output's equations after an iteration, best first."""
        found = [f for f in frontiers[name] if f["iteration"] == iteration]
        found.sort(key=lambda f: f["mse_val"])
        return tuple(f["program"]["equation"] for f in found)

    @cache  # the same equations are compared once, whatever the iteration
    def compare(chosen: tuple[tuple[str, ...], ...]) -> Pick:
        if not all(chosen):
            return Pick("failed", 0.0, failure="no candidate inside the budget")
        before = processor.used()
        _, scores = llm_ode_driver.rank_systems(
            chosen,
            (cell.dataset.train, cell.dataset.validation),
            cell.context,
            tuple(row["channels"]),
            seconds=plan["plan"]["system_selection"]["seconds_per_trajectory"],
        )
        best, taken = llm_ode_driver.best_system(scores), processor.used() - before
        if best is None:
            return Pick("failed", taken, failure="no candidate completed a rollout")
        return Pick("ready", taken, _equations(scores[best].equations, cell.context))

    iterations, found = latest(
        limit, states, lambda number: compare(tuple(front(n, number) for n in names))
    )
    searched = next((s.seconds for s in states if s.done == iterations), 0.0)
    return replace(
        found,
        seconds=searched + found.seconds,
        cut={"iterations": iterations or 0},
        costs={"search": searched, "selection": found.seconds},
    )


def _table(task: Task) -> samples.Table:
    """What LLM-SR's searches of one task were given."""
    plan = sealed_read(task.root / "plan.json")
    row, cell = plan["rows"][task.index], load_cell(task.release, task.cell)
    train = cell.dataset.train
    if train.name is not SplitName.TRAIN or cell.identity != row["public_identity"]:
        raise ValueError(f"{task.directory}: the inputs are not those of the search")
    values, labels = llm_sr_campaign.training_rows(
        plan["plan"], row, train, cell.context
    )
    return samples.Table(
        channels=tuple(row["channels"]),
        targets=task.outputs,
        description=row["prompt"],
        values=values,
        labels=labels,
        rows=tuple(t.number_of_rows for t in train.trajectories),
    )


def _search(task: Task, output: str) -> Path:
    return task.directory / f"llmsr-{output}"


def _spent(task: Task, output: str) -> float:
    return processor.total(_search(task, output) / "processor.jsonl")


@lru_cache(maxsize=1)
def _searches(task: Task) -> dict[str, samples.Search]:
    """The searches of one task. Both budgets read them, and each look is done once."""
    table = _table(task)
    return {k: samples.Search(_search(task, k), k, table) for k in task.outputs}


def audit(task: Task, count: int, lines: dict[str, int] | None = None) -> list[dict]:
    """Whether one program can stand for all with the same score, for every output.

    ``lines`` says how far each log is read, as in ``Pick.cut``; None is the end.
    """
    return [
        {"packet": task.packet, "output": output}
        | search.audit(count, lines and lines[output])
        for output, search in _searches(task).items()
    ]


def stopped_early(task: Task) -> list[dict]:
    """What a busy processor may have cost LLM-SR, for every output."""
    return [
        {"packet": task.packet, "output": output} | search.stopped_early()
        for output, search in _searches(task).items()
        if search.folder.is_dir()
    ]


def _best_programs(task: Task, lines: dict[str, int | None]) -> Pick:
    """Each output's best usable program among the first lines of its log, as one model.

    The seconds are those of the finishing step, as ``samples`` counts them.
    """
    walks = {}
    for output, search in _searches(task).items():
        try:
            walks[output] = search.walk(lines[output])
        except samples.RefusedHere as refusal:
            raise NeedsAttention(str(refusal)) from refusal
    found = Pick("ready", 0.0)
    for output, walk in walks.items():
        if walk.sample is None:
            why = f"no sample scored for {output}"
            if walk.scored:
                why = (
                    f"none of the {walk.scored} programs of {output} can be computed "
                    "in a forecast"
                )
            found = Pick("failed", 0.0, failure=why)
            break
    else:
        found = _joined(task, tuple(walk.sample for walk in walks.values()))
    costs = {
        "looks": {k: w.look_seconds for k, w in walks.items()},
        "fit of the kept program": {k: w.fit_seconds for k, w in walks.items()},
        "form of the model": found.seconds,
        "not charged": {
            "repeated fits": {
                k: w.repeated_seconds + w.fit_seconds for k, w in walks.items()
            }
        },
    }
    choice = {
        k: {
            "scored": w.scored,
            "first choice": w.first,
            "kept": {"sample": w.sample, "score": w.score, "rank": w.passed_over + 1},
            "passed over": {"read later rows": w.ahead, "do not run": w.stops},
        }
        for k, w in walks.items()
    }
    remark = "; ".join(
        f"{k}: passed over {w.passed_over} better programs that cannot be computed "
        f"in a forecast: {w.ahead} read later rows, {w.stops} do not run on a "
        f"single run (best score {w.first['score']:.4g}, kept "
        f"{'none' if w.score is None else format(w.score, '.4g')})"
        for k, w in walks.items()
        if w.passed_over
    )
    seconds = found.seconds + sum(w.seconds for w in walks.values())
    return replace(found, seconds=seconds, remark=remark, costs=costs, choice=choice)


@lru_cache(maxsize=256)
def _joined(task: Task, numbers: tuple[int, ...]) -> Pick:
    """The programs to keep, one per output, as one model; the seconds of doing so."""
    before, context, searches = processor.used(), _context(task), _searches(task)
    kept = dict(zip(searches, numbers, strict=True))
    found = {k: searches[k].kept(number) for k, number in kept.items()}
    model, equations = None, {k: equation for k, (_, equation) in found.items()}
    if all(equations.values()):
        try:
            compiled(equations, context)
            model = _equations(equations, context)
        except ModelValidationError:
            pass  # the grammar refuses what the program computes, so it is run
    if model is None:
        records = {k: record for k, (record, _) in found.items()}
        table = searches[task.outputs[0]].table
        model = _programs(records, table, context, _step(task))
    model["samples"] = kept
    return Pick("ready", processor.used() - before, model)


def _with_search(found: Pick, searched: dict[str, float]) -> Pick:
    """A pick of LLM-SR with the seconds of its searches."""
    return replace(
        found,
        seconds=found.seconds + sum(searched.values()),
        costs={"search": searched} | (found.costs or {}),
    )


def _samples(task: Task, limit: float) -> Pick:
    """LLM-SR's best usable programs at the limit.

    Every output is its own search with an equal share. What the finishing step needs is
    taken from all shares alike, so the moments to try are those at which a share ends
    one line of a log earlier.
    """
    spent = {}
    for output in task.outputs:
        log = processor.read(_search(task, output) / "processor.jsonl")
        spent[output] = np.cumsum([line["seconds"] for line in log])
    ends = np.concatenate([[0.0], *spent.values()])
    states = []
    for share in np.unique(ends[ends <= limit / _shares(task)]):
        done = {k: int(np.searchsorted(s, share, "right")) for k, s in spent.items()}
        total = sum(float(spent[k][n - 1]) for k, n in done.items() if n)
        states.append(State(done, total))
    lines, found = latest(limit, states, lambda done: _best_programs(task, done))
    done = lines or dict.fromkeys(task.outputs, 0)
    searched = {k: float(spent[k][n - 1]) if n else 0.0 for k, n in done.items()}
    return replace(_with_search(found, searched), cut={"samples": done})
