"""The model that every finished search hands over, for both tables.

A run is a folder with one campaign per method. Every campaign keeps its own files
and its own rule for choosing a model. This module only reads them. For a method, a
packet and a seed there are two models:

* ``published``: the method's own choice at the end of its published search. LLM-SR
  keeps its best program that can be computed in a forecast (``samples``);
* ``common``: the choice the same method would have made with the common budget. If the
  whole search stayed inside the budget, this is the same model. Otherwise the search is
  read up to the piece of work that ended inside the budget, together with the finishing
  step that turns it into a model. Settings, order of work and rule stay untouched.

A pick is ``ready`` with a model, ``failed`` if the method itself found none, or
``unfinished``. Anything else, such as an error of the program around a method, is
raised for a person to look at. It is never booked as the method's failure.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from math import prod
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
METHODS = ("sindy", "spec_sindy", "pysr", *D3_FAMILY, *LLM_ODE, *LLM_SR)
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

    @property
    def packet(self) -> str:
        return inputs.packet_of(self.cell)


@dataclass(frozen=True)
class Pick:
    """A model with the processor seconds that led to it, or why there is none."""

    status: str
    seconds: float | None
    model: dict | None = None
    failure: str | None = None
    cut: dict | None = None  # how far the search was read, None for its end
    remark: str = ""  # what a reader of the results has to know about the model


# ---------------------------------------------------------------------- tasks of a run
def tasks(run: Path, method: str, release: Path) -> list[Task]:
    """Every search of one method, in the order of its frozen plan."""
    root = run / method
    if method in CLASSICAL:
        lines = (root / "frozen" / "task_plan.jsonl").read_text().splitlines()
        found = [classical.load_task(root, i) for i in range(len(lines))]
        rows = [(t.task_index, t.benchmark_id, t.repetition) for t in found]
        folders = [classical.run_directory(root, t) for t in found]
    else:
        plan = sealed_read(root / "plan.json")
        rows = [(r["index"], r["benchmark_id"], r["repetition"]) for r in plan["rows"]]
        folders = [root / "results" / str(index) for index, _, _ in rows]
    outputs = {c: load_cell(release, c).context.targets for _, c, _ in rows}
    return [
        Task(method, root, index, cell, seed, outputs[cell], release, folder)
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
    }
    return read[task.method](task)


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
    model, seconds = _best_programs(task, dict.fromkeys(task.outputs))
    return _ready(model, seconds + sum(_spent(task, k) for k in task.outputs))


def same_samples(task: Task, model: dict) -> bool:
    """Whether a model of LLM-SR consists of the samples that its campaign rolled out.

    The campaign takes the best sample of all, also if it cannot be computed in a
    forecast, so its error can belong to another model.
    """
    result = json.loads((task.directory / "result.json").read_text())
    chosen = result.get("selected_samples") or {}
    return {k: v["sample_order"] for k, v in chosen.items()} == model["samples"]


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
    if whole.seconds is not None and whole.seconds <= limit:
        return whole
    if whole.status == "unfinished" and not _passed(task, limit):
        return whole
    read: Callable[[Task, float], Pick] = {
        "sindy": _tried,
        "spec_sindy": _tried,
        "pysr": _tried,
        **dict.fromkeys(D3_FAMILY, _generations),
        **dict.fromkeys(LLM_ODE, _iterations),
        **dict.fromkeys(LLM_SR, _samples),
    }[task.method]
    found = read(task, limit)
    # What LLM-SR passed over is said for each moment, all else for the whole search.
    return found if task.method in LLM_SR else replace(found, remark=whole.remark)


def _passed(task: Task, limit: float) -> bool:
    """Whether a search that still runs has used up its budget."""
    if task.method not in LLM_SR:
        return _seconds(task) > limit
    share = limit / len(task.outputs)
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
    """A moment of a search: what it had done, its seconds, and its last step's size."""

    done: Any
    seconds: float
    size: float = 1.0


def settle(
    limit: float,
    states: Sequence[State],
    finish: Callable[[Any], tuple[Pick | dict, float]],
    rate: float = 0.0,
    rounds: int = 8,
) -> tuple[Any, Pick | dict, float]:
    """The latest state that stays inside the limit together with its last step.

    The last step turns a state into a model, and its time is only known after it was
    done: ``finish`` returns both. So states are tried between the latest one that fits
    and the earliest one that does not. The time per ``size`` of the last try says which
    one is next, and ``rate`` is a first guess.
    """
    best: tuple[int, Pick | dict, float] | None = None
    high = sum(s.seconds <= limit for s in states)
    for _ in range(rounds):
        low = -1 if best is None else best[0]
        if high - low <= 1:
            break
        between = range(low + 1, high)
        fits = [
            i for i in between if states[i].seconds + rate * states[i].size <= limit
        ]
        number = fits[-1] if fits else (low + high) // 2
        found, last = finish(states[number].done)
        if states[number].seconds + last <= limit:
            best = number, found, states[number].seconds + last
        else:
            high = number
        rate = last / states[number].size
    if best is None:
        return None, Pick("failed", None, failure="no model inside the budget"), 0.0
    return states[best[0]].done, best[1], best[2]


def _tried(task: Task, limit: float) -> Pick:
    """SINDy's thresholds or PySR's candidates that were judged inside the limit."""
    log = processor.read(task.directory / "processor.jsonl")
    count, seconds = _inside(log, limit)
    if any(line["stage"] == "search" for line in log[count:]):
        raise NeedsRun(f"{task.directory}: the search itself is longer than the limit")
    judged = sum(line["stage"] == "selection" for line in log[:count])
    lines = (task.directory / "tried.jsonl").read_text().splitlines()[:judged]
    good = [t for t in map(json.loads, lines) if t["validation_nmse"] is not None]
    cut = {"models_judged": judged}
    if not good:
        return Pick("failed", seconds, failure="no model inside the budget", cut=cut)

    def rank(t: dict) -> tuple:  # both methods' own order, ties included
        return t["validation_nmse"], -t.get("threshold", 0), [*t["equations"].values()]

    best = min(good, key=rank)["equations"]
    return _ready(_equations(best, _context(task)), seconds, cut)


def _generations(task: Task, limit: float) -> Pick:
    """D3's and HDTwinGen's best model after the generations inside the limit."""
    log = processor.read(task.directory / "processor.jsonl")
    lines, seconds = _inside(log, limit)
    # A search that was stopped between its checkpoint and its log lacks one line.
    count = log[lines - 1]["generation"] + 1 if lines else 0
    keep = sealed_read(task.root / "plan.json")["plan"]["keep_top_samples"]
    models, _, _ = replay(_records(task)[:count], keep)
    cut = {"generations": count}
    if not models:
        return Pick("failed", seconds, failure="no model inside the budget", cut=cut)
    best = models[0]
    payload = {
        "candidate": best["candidate"],
        "parameters": best["parameters"],
        "networks": best["reply"].get("networks"),
        "network_weights": best.get("network_weights"),
    }
    return _ready(_increments(payload, _context(task), _step(task)), seconds, cut)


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

    fronts = {name: Counter(f["iteration"] for f in frontiers[name]) for name in names}
    states, spent = [], 0.0
    for number in range(1, len(log) // len(names) + 1):
        spent += sum(
            x["seconds"] for x in log[(number - 1) * len(names) :][: len(names)]
        )
        systems = prod(fronts[name][number] for name in names)
        states.append(State(number, spent, max(systems, 1)))

    def finish(iterations: int) -> tuple[Pick | dict, float]:
        before = processor.used()
        model = choice(iterations)
        return model, processor.used() - before

    def choice(iterations: int) -> Pick | dict:
        chosen = []
        for name in names:
            front = [f for f in frontiers[name] if f["iteration"] == iterations]
            front.sort(key=lambda f: f["mse_val"])
            chosen.append(tuple(f["program"]["equation"] for f in front))
        if not all(chosen):
            return Pick("failed", None, failure="no candidate inside the budget")
        _, scores = llm_ode_driver.rank_systems(
            tuple(chosen),
            (cell.dataset.train, cell.dataset.validation),
            cell.context,
            tuple(row["channels"]),
            seconds=plan["plan"]["system_selection"]["seconds_per_trajectory"],
        )
        best = llm_ode_driver.best_system(scores)
        if best is None:
            return Pick("failed", None, failure="no candidate completed a rollout")
        return _equations(scores[best].equations, cell.context)

    iterations, model, seconds = settle(limit, states, finish, _comparison_rate(task))
    return _ready(model, seconds, {"iterations": iterations or 0})


def _comparison_rate(task: Task) -> float:
    """Seconds per system in the comparison at the end of LLM-ODE's search, if any."""
    result = _sealed_result(task)
    spent = [
        line["seconds"]
        for line in processor.read(task.directory / "processor.jsonl")
        if line["stage"] == "selection"
    ]
    systems = (result or {}).get("accounting", {}).get("systems")
    return spent[-1] / systems if spent and systems else 0.0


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


def audit(task: Task, count: int) -> list[dict]:
    """Whether one program can stand for all with the same score, for every output."""
    return [
        {"packet": task.packet, "seed": task.seed, "output": output}
        | search.audit(count)
        for output, search in _searches(task).items()
    ]


def _best_programs(
    task: Task, last: dict[str, int | None]
) -> tuple[Pick | dict, float]:
    """Each output's best program among its first samples, as one model.

    The seconds are those of the last step, as ``samples`` counts them.
    """
    kept, seconds, searches = {}, 0.0, _searches(task)
    for output, search in searches.items():
        try:
            one = search.best(last[output])
        except samples.RefusedHere as refusal:
            raise NeedsAttention(str(refusal)) from refusal
        if one is None:
            return Pick("failed", None, failure=f"no sample scored for {output}"), 0.0
        kept[output], seconds = one, seconds + one.seconds
    before, context = processor.used(), _context(task)
    model, equations = None, {k: one.equation for k, one in kept.items()}
    if all(equations.values()):
        try:
            compiled(equations, context)
            model = _equations(equations, context)
        except ModelValidationError:
            pass  # the grammar refuses what the program computes, so it is run
    if model is None:
        records = {k: one.record for k, one in kept.items()}
        table = searches[task.outputs[0]].table
        model = _programs(records, table, context, _step(task))
    model["samples"] = {k: one.sample for k, one in kept.items()}
    remark = "; ".join(
        f"{k}: passed over {one.passed_over} better programs that cannot be computed "
        f"in a forecast: {one.ahead} read later rows, {one.stops} do not run on a "
        f"single run (best score {one.best_score:.4g}, kept {one.score:.4g})"
        for k, one in kept.items()
        if one.passed_over
    )
    seconds += processor.used() - before
    return Pick("ready", None, model, remark=remark), seconds


def _samples(task: Task, limit: float) -> Pick:
    """LLM-SR's best samples at the limit; every output has an equal share of it.

    Every output is its own search. Line ``i`` of its log belongs to sample ``i + 1``,
    and the first line to the program of the specification, sample 0.
    """
    spent = {
        k: np.cumsum([x["seconds"] for x in processor.read(log)])
        for k, log in (
            (k, _search(task, k) / "processor.jsonl") for k in task.outputs
        )
    }

    def after(reserve: float) -> State:
        share = (limit - reserve) / len(spent)
        done = {k: int(np.searchsorted(s, share, "right")) for k, s in spent.items()}
        return State(done, sum(float(spent[k][n - 1]) for k, n in done.items() if n))

    # What is kept free for the looks and fits after the search, from all to nothing.
    states = [after(reserve) for reserve in np.linspace(limit, 0, 1001)]
    last, model, seconds = settle(
        limit, states, lambda done: _best_programs(task, done), rounds=20
    )
    return _ready(model, seconds, {"samples": last})
