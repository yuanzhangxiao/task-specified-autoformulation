"""Run all searches of a run on this machine, each on the processor it is given.

A run is a folder with one frozen campaign per method. Its searches differ a lot:
LLM-SR's program form keeps a processor busy for a long time, others mostly wait for the
language model. So every worker owns one processor and takes the kinds of work it was
told to take, in that order. Several workers may share a processor for work that waits.
Nothing runs outside its processor, because LLM-SR stops an evaluation after 30 seconds
of wall time, in both of its forms, and a shared processor takes that time away from it.
So a search of its program form has its processor alone, at most four of its expression
form share one, and LLM-ODE, which has no such limit, only gets the time that is left.

A search that ends without a result goes back to the end of the queue and is tried again
after a pause: an outage, a full disk or a broken reply is not the method's failure.
After the last try it is reported as lost, and the queue goes on. Every campaign knows
which of its tasks are done, so an interrupted run continues when it is started again.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from autoformalism.expansion_baselines import picks
from autoformalism.rebuttal.hosted_models import (
    HOSTED_MODELS,
    PLACES,
    HostedModel,
    make_places,
)
from autoformalism.rebuttal.llm_sr_driver import SEARCH_RECORD

REPO = Path(__file__).resolve().parents[3]
KINDS = ("programs", "expressions", "short")  # what a worker can be told to take
PAUSES = (60.0, 600.0, 3600.0, 3600.0)  # after the first, second ... try without result
ROOM = 1_500_000_000  # free bytes on the disk below which nothing new is started
ATTENTION = 5  # exit status of ``freeze`` if a person has to look at a result
SHARE = 4  # searches of LLM-SR's expression form that one processor can take
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
SCRIPTS = {
    **dict.fromkeys(picks.CLASSICAL, "phase_c_classical.py"),
    "spec_sindy": "phase_b_nine_case_spec_sindy.py",
    **dict.fromkeys(picks.D3_FAMILY, "phase_b_nine_case_d3.py"),
    **dict.fromkeys(picks.LLM_ODE, "phase_c_llm_ode.py"),
    **dict.fromkeys(picks.LLM_SR, "phase_c_llm_sr.py"),
    **dict.fromkeys(picks.HIDDEN, "expansion_hidden.py"),
}


@dataclass(frozen=True)
class Places:
    """Where the environments, the vendored methods and the inputs are."""

    release: Path
    models: Path
    python: Path
    classical_python: Path
    julia_depot: Path
    llm_ode: Path
    llm_sr: Path
    jax: Path  # packages of their own, beside the environment that all others use


@dataclass(frozen=True)
class Job:
    """One piece of work; ``done`` says whether its result is there."""

    name: str
    kind: str
    command: tuple[str, ...]
    done: Callable[[], bool]
    after: tuple[str, ...] = ()  # one more command once the result is there
    needs: tuple[str, ...] = ()  # jobs that have to be done before
    yields: bool = False  # it only gets the processor time that is left


@dataclass(frozen=True)
class Worker:
    """A processor and the kinds of work it takes, in this order."""

    processor: int
    kinds: tuple[str, ...]


def workers(specification: Sequence[str]) -> list[Worker]:
    """``0-11:programs,short`` or, with three workers on each, ``12-15x3:short``."""
    found = []
    for text in specification:
        match = re.fullmatch(r"(\d+)(?:-(\d+))?(?:x(\d+))?:([a-z,]+)", text)
        if not match:
            raise ValueError(f"{text!r} is not of the form 0-11:programs,short")
        first, last, times, names = match.groups()
        kinds = tuple(names.split(","))
        if unknown := set(kinds) - set(KINDS):
            raise ValueError(f"unknown kind of work: {', '.join(sorted(unknown))}")
        numbers = range(int(first), int(last or first) + 1)
        found += [Worker(n, kinds) for _ in range(int(times or 1)) for n in numbers]
    return found


# ------------------------------------------------------------------- the jobs of a run
def fault(task: picks.Task, result: dict) -> str | None:
    """Why a result is no result of the method, if repeating the search can help."""
    status = result.get("status")
    if status == "endpoint_unavailable":
        return "outage"
    if task.method in picks.LLM_ODE:
        return picks.stopped_by(result)
    if task.method in (*picks.CLASSICAL, "spec_sindy") and status == "failed":
        said = str(result.get("error"))
        return None if any(n in said for n in picks.NO_SUPPORT) else said
    return None


def has_result(task: picks.Task) -> bool:
    """Whether a search is done. A result that came from a fault is put aside."""
    name = "run_status.json" if task.method in picks.CLASSICAL else "result.json"
    path = task.directory / name
    if not path.is_file():
        return False
    if fault(task, json.loads(path.read_text())) is None:
        return True
    number = 1
    while (aside := path.with_name(f"{path.stem}.fault-{number}.json")).exists():
        number += 1
    path.rename(aside)
    return False


def jobs(run: Path, places: Places, methods: Sequence[str]) -> list[Job]:
    """The work of a run: first seeds first, and LLM-SR's sealing after its searches."""
    found: list[tuple[int, Job]] = []
    for method in methods:
        python, extra = places.python, ()
        if method in picks.CLASSICAL:
            python = places.classical_python
            depot = str(places.julia_depot)
            extra = ("--release", str(places.release), "--julia-depot", depot)
        for task in picks.tasks(run, method, places.release):
            call = (str(python), str(REPO / "scripts" / SCRIPTS[method]), "run")
            call += ("--root", str(task.root), "--index", str(task.index), *extra)
            name = f"{method}-{task.index}"
            freeze = (str(places.python), str(REPO / "scripts/expansion_baselines.py"))
            freeze += ("freeze", "--run", str(run), "--release", str(places.release))
            freeze += ("--output", str(places.models), "--methods", method)
            freeze += ("--index", str(task.index))
            done = (lambda t: lambda: has_result(t))(task)
            kind = {"llm_sr": "programs", "llm_sr_expression": "expressions"}.get(
                method, "short"
            )
            searches = []
            for output in task.outputs if method in picks.LLM_SR else ():
                record = task.directory / f"llmsr-{output}" / SEARCH_RECORD
                one = (*call, "--target", output)
                searches.append(Job(f"{name}-{output}", kind, one, record.is_file))
            needs = tuple(job.name for job in searches)
            whole = Job(name, kind, call, done, freeze, needs, method in picks.LLM_ODE)
            found += [(task.seed, job) for job in (*searches, whole)]
    return [job for _, job in sorted(found, key=lambda pair: pair[0])]


def language_model(todo: Sequence[picks.Task]) -> HostedModel | None:
    """The model that all searches of a run use; a run belongs to one model."""
    named = {task.model for task in todo} - {None}
    if len(named) > 1:
        raise ValueError(f"the run names several models: {', '.join(sorted(named))}")
    return HOSTED_MODELS[named.pop()] if named else None


def environment(places: Places, model: HostedModel | None = None) -> dict[str, str]:
    """One thread per process, and the places and the route that the campaigns need."""
    asked = {}
    if model is not None:
        asked["AF_VLLM_BASE_URL"] = model.base_url
        if model.at_once is not None:
            folder = places.models.parent / "requests"
            make_places(folder, model.at_once)
            asked[PLACES] = str(folder)
    return {
        **os.environ,
        **dict.fromkeys(THREADS, "1"),
        "PYTHONPATH": f"{REPO / 'src'}:{places.jax}",
        "PYTHONHASHSEED": "0",
        "AF_ENDPOINT_KIND": "jetstream2_hosted",
        "AF_LLM_ODE_ROOT": str(places.llm_ode),
        "AF_LLM_SR_ROOT": str(places.llm_sr),
        **asked,
    }


# ------------------------------------------------------------------------- the queue
class Queue:
    """Hands every job to one worker, and takes back what ended without a result."""

    def __init__(self, todo: Sequence[Job], pauses: Sequence[float] = PAUSES) -> None:
        self._lock, self._pauses = threading.Lock(), tuple(pauses)
        self._todo = [(job, 0.0) for job in todo]  # with the earliest time to start
        self._tries: dict[str, int] = {}
        self._open = {job.name: job.kind for job in todo}  # neither done nor lost
        self.lost: list[str] = []

    def take(self, kinds: Sequence[str]) -> Job | None:
        """The first job of the first kind that can start now."""
        with self._lock:
            for kind in kinds:
                for item in self._todo:
                    job, earliest = item
                    if (
                        job.kind == kind
                        and earliest <= time.monotonic()
                        and not any(name in self._open for name in job.needs)
                    ):
                        self._todo.remove(item)
                        return job
        return None

    def finish(self, job: Job) -> None:
        with self._lock:
            del self._open[job.name]

    def give_back(self, job: Job) -> str:
        """Try a job again later, or give it up together with what needs it."""
        with self._lock:
            tries = self._tries[job.name] = self._tries.get(job.name, 0) + 1
            if tries <= len(self._pauses):
                pause = self._pauses[tries - 1]
                self._todo.append((job, time.monotonic() + pause))
                return f"no result, try {tries + 1} in {pause / 60:.0f} min"
            gone = {job.name}
            gone |= {j.name for j, _ in self._todo if gone & set(j.needs)}
            self._todo = [(j, t) for j, t in self._todo if j.name not in gone]
            for name in sorted(gone):
                del self._open[name]
                self.lost.append(name)
            return f"LOST after {tries} tries: {', '.join(sorted(gone))}"

    def more(self, kinds: Sequence[str]) -> bool:
        """Whether a job of these kinds is waiting or can still come back."""
        with self._lock:
            return any(kind in kinds for kind in self._open.values())


def _run(
    processor: int,
    command: Sequence[str],
    log,
    base: dict[str, str],
    yields: bool = False,
) -> int:
    where = []
    if sys.platform == "linux":
        idle = ["chrt", "--idle", "0"] if yields else []
        where = ["taskset", "-c", str(processor), *idle]
    return subprocess.run(
        [*where, *command],
        stdout=log,
        stderr=subprocess.STDOUT,
        env=base,
        cwd=REPO,
        check=False,
    ).returncode


def do(job: Job, processor: int, logs: Path, base: dict[str, str]) -> str | None:
    """One try. What happened if the result is there afterwards, and None if not."""
    began, was_done = time.time(), job.done()
    with (logs / f"{job.name}.log").open("a") as log:
        if not was_done:
            code = _run(processor, job.command, log, base, job.yields)
            if not job.done():
                log.write(f"\nno result, exit status {code}\n")
                return None
        said = (
            "was done" if was_done else f"done in {(time.time() - began) / 60:.1f} min"
        )
        code = _run(processor, job.after, log, base) if job.after else 0
    if code == ATTENTION:
        return f"{said}, BUT SOMEBODY HAS TO LOOK AT IT, see its log"
    return f"{said}, BUT ITS MODEL WAS NOT WRITTEN, see its log" if code else said


def check_staff(todo: Sequence[Job], staff: Sequence[Worker]) -> None:
    """Every kind of work needs a worker, on a processor that exists and has room."""
    if missing := {j.kind for j in todo} - {k for w in staff for k in w.kinds}:
        raise ValueError(f"no worker takes {', '.join(sorted(missing))}")
    for number in sorted({w.processor for w in staff}):
        kinds = [w.kinds for w in staff if w.processor == number]
        if len(kinds) > 1 and any("programs" in k for k in kinds):
            raise ValueError(f"processor {number} takes programs, so one worker only")
        if sum("expressions" in k for k in kinds) > SHARE:
            raise ValueError(f"processor {number} has room for {SHARE} expressions")
    if sys.platform == "linux":
        there = os.sched_getaffinity(0)
        if other := {w.processor for w in staff} - there:
            raise ValueError(f"there is no processor {min(other)} here")


def work(
    run: Path,
    todo: Sequence[Job],
    staff: Sequence[Worker],
    base: dict[str, str],
    *,
    pauses: Sequence[float] = PAUSES,
    room: int = ROOM,
) -> list[str]:
    """Do all jobs; every worker is a thread that starts processes. The lost ones."""
    check_staff(todo, staff)
    logs, queue = run / "logs", Queue(todo, pauses)
    logs.mkdir(parents=True, exist_ok=True)

    def say(text: str) -> None:
        with contextlib.suppress(OSError):  # a full disk must not end the work
            print(f"{time.strftime('%F %T', time.gmtime())}Z {text}", flush=True)

    def serve(worker: Worker) -> None:
        warned = 0.0
        while queue.more(worker.kinds):
            free = shutil.disk_usage(run).free
            if free < room:
                if time.monotonic() - warned > 3600 or not warned:
                    warned = time.monotonic()
                    say(f"cpu {worker.processor} WAITS, only {free / 1e9:.1f} GB free")
                time.sleep(min(30.0, max(pauses, default=1.0)))
                continue
            job = queue.take(worker.kinds)
            if job is None:
                time.sleep(min(20.0, max(pauses, default=1.0)))
                continue
            try:
                said = do(job, worker.processor, logs, base)
            except Exception as error:  # one job must not end a worker
                said = None
                say(f"{job.name}: {type(error).__name__}: {error}")
            if said is None:
                said = queue.give_back(job)
            else:
                queue.finish(job)
            say(f"cpu {worker.processor} {job.name}: {said}")

    say(f"{len(todo)} jobs, {len(staff)} workers")
    threads = [threading.Thread(target=serve, args=(w,)) for w in staff]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    lost = ", ".join(queue.lost)
    say(f"finished, LOST: {lost}" if lost else "finished, nothing lost")
    return queue.lost
