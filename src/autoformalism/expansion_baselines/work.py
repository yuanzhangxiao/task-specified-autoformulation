"""Run all searches of a run on this machine, each on the processor it is given.

A run is a folder with one frozen campaign per method. Its searches differ a lot:
LLM-SR's program form keeps a processor busy for days, others mostly wait for the
language model. So every worker owns one processor and takes the kinds of work it was
told to take, in that order. Several workers may share a processor for work that waits.
Nothing runs outside its processor, because LLM-SR stops a program after 30 seconds of
wall time and a shared processor would take that time away from it.

Every campaign knows which of its tasks are done, so a run that was interrupted simply
continues. A search that an outage stopped is repeated and never booked as a failure.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from autoformalism.expansion_baselines import picks
from autoformalism.rebuttal.llm_sr_driver import SEARCH_RECORD

REPO = Path(__file__).resolve().parents[3]
KINDS = ("programs", "expressions", "short")  # what a worker can be told to take
TRIES, PAUSE = 3, 60.0
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
SCRIPTS = {
    **dict.fromkeys(picks.CLASSICAL, "phase_c_classical.py"),
    "spec_sindy": "phase_b_nine_case_spec_sindy.py",
    **dict.fromkeys(picks.D3_FAMILY, "phase_b_nine_case_d3.py"),
    **dict.fromkeys(picks.LLM_ODE, "phase_c_llm_ode.py"),
    **dict.fromkeys(picks.LLM_SR, "phase_c_llm_sr.py"),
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


@dataclass(frozen=True)
class Job:
    """One piece of work; ``done`` says whether its result is there."""

    name: str
    kind: str
    command: tuple[str, ...]
    done: Callable[[], bool]
    after: tuple[tuple[str, ...], ...] = ()
    ready: Callable[[], bool] = field(default=lambda: True)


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
        for _ in range(int(times or 1)):
            numbers = range(int(first), int(last or first) + 1)
            found += [Worker(n, kinds) for n in numbers]
    return found


def _result(task: picks.Task) -> bool:
    """Whether a task has a result. One that an outage stopped is put aside."""
    name = "run_status.json" if task.method in picks.CLASSICAL else "result.json"
    path = task.directory / name
    if not path.is_file():
        return False
    if json.loads(path.read_text()).get("status") != "endpoint_unavailable":
        return True
    number = 1
    while (aside := path.with_name(f"{path.stem}.outage-{number}.json")).exists():
        number += 1
    path.rename(aside)
    return False


def pack(task: picks.Task) -> None:
    """Compress the curves that LLM-SR's searches logged; the samples stay as is."""
    for output in task.outputs:
        folder = task.directory / f"llmsr-{output}"
        curves = [
            p
            for p in folder.iterdir()
            if p.name.startswith(("events.out", "Total Sample", "Legal_Illegal"))
        ]
        if curves and (folder / SEARCH_RECORD).is_file():
            target = folder / "tensorboard.tar.gz"
            with tarfile.open(target, "w:gz") as archive:
                for path in curves:
                    archive.add(path, arcname=path.name)
            for path in curves:
                for inner in sorted(path.rglob("*"), reverse=True):
                    inner.unlink()
                path.rmdir() if path.is_dir() else path.unlink()


def jobs(run: Path, places: Places, methods: Sequence[str]) -> list[Job]:
    """The work of a run: first seeds first, and LLM-SR's sealing after its searches."""
    found: list[tuple[int, Job]] = []
    for method in methods:
        python = places.python
        extra: tuple[str, ...] = ()
        if method in picks.CLASSICAL:
            python = places.classical_python
            extra = ("--release", str(places.release))
            extra += ("--julia-depot", str(places.julia_depot))
        for task in picks.tasks(run, method, places.release):
            call = (str(python), str(REPO / "scripts" / SCRIPTS[method]), "run")
            call += ("--root", str(task.root), "--index", str(task.index), *extra)
            name = f"{method}-{task.index}"
            freeze = (str(places.python), str(REPO / "scripts/expansion_baselines.py"))
            freeze += ("freeze", "--run", str(run), "--release", str(places.release))
            freeze += ("--output", str(places.models), "--methods", method)
            freeze += ("--index", str(task.index))
            done = (lambda t: lambda: _result(t))(task)
            if method not in picks.LLM_SR:
                found.append((task.seed, Job(name, "short", call, done, (freeze,))))
                continue
            kind = "programs" if method == "llm_sr" else "expressions"
            folders = [task.directory / f"llmsr-{k}" for k in task.outputs]
            records = [folder / SEARCH_RECORD for folder in folders]
            for output, record in zip(task.outputs, records, strict=True):
                one = (*call, "--target", output)
                search = Job(f"{name}-{output}", kind, one, record.is_file)
                found.append((task.seed, search))
            ready = (lambda r: lambda: all(p.is_file() for p in r))(records)
            found.append((task.seed, Job(name, kind, call, done, (freeze,), ready)))
    return [job for _, job in sorted(found, key=lambda pair: pair[0])]


def environment(places: Places) -> dict[str, str]:
    """One thread per process and the places that the campaigns ask for."""
    return {
        **os.environ,
        **dict.fromkeys(THREADS, "1"),
        "PYTHONPATH": str(REPO / "src"),
        "PYTHONHASHSEED": "0",
        "AF_ENDPOINT_KIND": "jetstream2_hosted",
        "AF_LLM_ODE_ROOT": str(places.llm_ode),
        "AF_LLM_SR_ROOT": str(places.llm_sr),
    }


class Queue:
    """Hands the jobs out; a job that is not ready yet is passed over."""

    def __init__(self, todo: Sequence[Job]) -> None:
        self._todo, self._lock, self._running = list(todo), threading.Lock(), 0

    def take(self, kinds: Sequence[str]) -> Job | None:
        """The first ready job of the first kind that has one."""
        with self._lock:
            for kind in kinds:
                for job in self._todo:
                    if job.kind == kind and job.ready():
                        self._todo.remove(job)
                        self._running += 1
                        return job
        return None

    def finish(self) -> None:
        with self._lock:
            self._running -= 1

    def waiting(self, kinds: Sequence[str]) -> bool:
        """Whether a job of these kinds can still come up."""
        with self._lock:
            return self._running > 0 and any(j.kind in kinds for j in self._todo)


def _pinned(processor: int, command: Sequence[str]) -> list[str]:
    where = ["taskset", "-c", str(processor)] if sys.platform == "linux" else []
    return [*where, *command]


def do(job: Job, processor: int, logs: Path, base: dict[str, str]) -> str:
    """Run one job until its result is there, at most a few times. The outcome."""
    if job.done():
        return "was done"
    began = time.time()
    with (logs / f"{job.name}.log").open("a") as log:
        for attempt in range(1, TRIES + 1):
            code = subprocess.run(
                _pinned(processor, job.command),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=base,
                cwd=REPO,
                check=False,
            ).returncode
            if job.done():
                break
            log.write(f"\nno result after try {attempt}, exit status {code}\n")
            log.flush()
            time.sleep(PAUSE * attempt)
        else:
            return "NO RESULT, see its log"
        for command in job.after:
            subprocess.run(
                _pinned(processor, command),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=base,
                cwd=REPO,
                check=False,
            )
    return f"done in {(time.time() - began) / 60:.1f} min"


def work(run: Path, places: Places, staff: Sequence[Worker], methods: Sequence[str]):
    """Do all jobs of a run; every worker is a thread that starts processes."""
    logs = run / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    todo, base = jobs(run, places, methods), environment(places)
    if missing := {j.kind for j in todo} - {k for w in staff for k in w.kinds}:
        raise ValueError(f"no worker takes {', '.join(sorted(missing))}")
    queue = Queue(todo)

    def serve(worker: Worker) -> None:
        while True:
            job = queue.take(worker.kinds)
            if job is None:
                if not queue.waiting(worker.kinds):
                    return
                time.sleep(20)
                continue
            try:
                said = do(job, worker.processor, logs, base)
            except Exception as error:  # one job must not end a worker
                said = f"NO RESULT: {type(error).__name__}: {error}"
            finally:
                queue.finish()
            stamp = time.strftime("%F %T", time.gmtime())
            print(f"{stamp}Z cpu {worker.processor} {job.name}: {said}", flush=True)

    print(f"{len(todo)} jobs, {len(staff)} workers", flush=True)
    threads = [threading.Thread(target=serve, args=(w,)) for w in staff]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    print(f"{time.strftime('%F %T', time.gmtime())}Z finished", flush=True)
