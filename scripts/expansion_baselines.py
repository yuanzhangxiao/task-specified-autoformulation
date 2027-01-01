#!/usr/bin/env python3
"""The external baselines on the expansion packets, from inputs to forecasts.

    stage     write the packets as inputs of the baselines
    prepare   freeze one plan per method into a run
    work      do all searches of a run, each on its own processor
    status    say how far a run is
    freeze    write the models that are ready, and the list of their digests
    check     run the final models on training runs, beside their campaigns' own errors
    audit     fit some programs of LLM-SR that another one stood for
    stops     fit the evaluations of LLM-SR that a busy processor may have cut short
    effort    list the waiting, the requests and the tokens of every search
    forecast  answer the requests of a study with frozen models

``docs/EXPANSION_EXTERNAL_BASELINES.md`` explains the rules.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from autoformalism.expansion_baselines import (
    forecast,
    inputs,
    picks,
    plans,
    processor,
    samples,
    work,
)

REPO = Path(__file__).resolve().parents[1]
BUDGET = REPO / "configs/expansion_baselines/budget.json"
HOME = Path(os.environ.get("AF_HOME", Path.home() / "af"))
COMMANDS = (
    "stage",
    "prepare",
    "work",
    "status",
    "freeze",
    "check",
    "audit",
    "stops",
    "effort",
    "forecast",
)


def _commit() -> str:
    """The commit of the code that reads, marked if the checkout has other content."""

    def git(*command: str) -> str:
        call = ["git", "-C", str(REPO), *command]
        return subprocess.run(call, capture_output=True, text=True).stdout.strip()

    return git("rev-parse", "HEAD") + ("+changes" if git("status", "--short") else "")


def _methods(run: Path, named: list[str] | None) -> list[str]:
    """The methods asked for, or all that the run has a plan for."""
    there = [m for m in picks.METHODS if (run / m).is_dir()]
    if named and (lost := set(named) - set(there)):
        raise SystemExit(f"the run has no plan for {', '.join(sorted(lost))}")
    return named or there


def _freeze(args: argparse.Namespace) -> None:
    limit, rows, look = plans.limit_seconds(BUDGET), [], []
    for method in _methods(args.run, args.methods):
        for task in picks.tasks(args.run, method, args.release):
            if args.index not in (None, task.index):
                continue
            try:
                rows += forecast.freeze(
                    task, args.output, limit, args.budgets, _commit()
                )
            except (picks.NeedsAttention, picks.NeedsRun) as error:
                look.append(f"{task.entry('')} {task.packet}: {error}")
    print(forecast.as_csv(rows), end="")
    if look:
        print("SOMEBODY HAS TO LOOK AT:", *look, sep="\n", file=sys.stderr)
        raise SystemExit(work.ATTENTION)


def _status(args: argparse.Namespace) -> None:
    """One line per search that has begun, and the counts per method."""
    for method in _methods(args.run, args.methods):
        found = picks.tasks(args.run, method, args.release)
        logs = {t: sorted(t.directory.rglob("processor.jsonl")) for t in found}
        done = sum(
            (t.directory / "result.json").is_file()
            or (t.directory / "run_status.json").is_file()
            for t in found
        )
        begun = sum(bool(v) for v in logs.values())
        print(f"{method}: {done} done, {begun - done} begun, {len(found)} in all")
        for task, paths in logs.items():
            for path in paths if args.long else []:
                lines = processor.read(path)
                minutes = sum(line["seconds"] for line in lines) / 60
                where = path.parent.relative_to(args.run)
                print(f"  s{task.seed} {where}: {len(lines)} steps, {minutes:.1f} min")


def main() -> None:
    """Dispatch one command."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    command = {name: commands.add_parser(name) for name in COMMANDS}
    command["stage"].add_argument("--packets", type=Path, required=True)
    command["stage"].add_argument("--output", type=Path, required=True)
    command["prepare"].add_argument("--plans", type=Path, required=True)
    for name in COMMANDS[1:-1]:
        command[name].add_argument("--run", type=Path, required=True)
        command[name].add_argument("--release", type=Path, required=True)
    for name in ("work", "status", "freeze", "check", "effort"):
        command[name].add_argument("--methods", nargs="+", choices=picks.METHODS)
    command["work"].add_argument("--workers", nargs="+", required=True)
    command["work"].add_argument(
        "--plan", action="store_true", help="only say what there is to do"
    )
    command["status"].add_argument("--long", action="store_true")
    command["freeze"].add_argument("--output", type=Path, required=True)
    for name in ("freeze", "audit", "stops"):
        command[name].add_argument("--index", type=int)
        command[name].add_argument(
            "--jobs", type=int, default=1, help="fits of LLM-SR's programs at once"
        )
    command["audit"].add_argument("--count", type=int, default=50)
    command["stops"].add_argument("--methods", nargs="+", choices=picks.LLM_SR)
    command["freeze"].add_argument(
        "--budgets", nargs="+", choices=picks.BUDGETS, default=list(picks.BUDGETS)
    )
    for name in ("check", "forecast"):
        command[name].add_argument("--models", type=Path, required=True)
    command["forecast"].add_argument("--handout", type=Path, required=True)
    command["forecast"].add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())

    samples.JOBS = getattr(args, "jobs", 1)
    if args.command == "stage":
        print(json.dumps(inputs.stage(args.packets, args.output)))
    elif args.command == "prepare":
        print(json.dumps(plans.prepare(args.plans, args.release, args.run)))
    elif args.command == "work":
        places = work.Places(
            release=args.release,
            models=args.run / "models",
            python=HOME / "venv/bin/python",
            classical_python=HOME / "venv-classical/bin/python",
            julia_depot=HOME / "julia-depot-pysr-1.5.9",
            llm_ode=HOME / "vendor/llm-ode",
            llm_sr=HOME / "vendor/LLM-SR",
            jax=HOME / "site-jax-0.12.1",
        )
        staff = work.workers(args.workers)
        todo = work.jobs(args.run, places, _methods(args.run, args.methods))
        work.check_staff(todo, staff)
        if args.plan:
            for kind in work.KINDS:
                count = sum(j.kind == kind for j in todo)
                takers = sum(kind in w.kinds for w in staff)
                print(f"{kind}: {count} jobs, {takers} workers")
            return
        methods = _methods(args.run, args.methods)
        asked = [t for m in methods for t in picks.tasks(args.run, m, args.release)]
        base = work.environment(places, work.language_model(asked))
        if work.work(args.run, todo, staff, base):
            raise SystemExit(1)
    elif args.command == "status":
        _status(args)
    elif args.command == "freeze":
        _freeze(args)
    elif args.command == "check":
        for method in _methods(args.run, args.methods):
            for task in picks.tasks(args.run, method, args.release):
                print(json.dumps(forecast.compare(task, args.models)), flush=True)
    elif args.command == "audit":
        limit = plans.limit_seconds(BUDGET)
        for task in picks.tasks(args.run, "llm_sr", args.release):
            if args.index not in (None, task.index):
                continue
            for budget in picks.BUDGETS:
                cut = picks.common(task, limit).cut if budget == "common" else None
                for line in picks.audit(task, args.count, cut and cut["samples"]):
                    print(json.dumps({"entry": task.entry(budget)} | line), flush=True)
    elif args.command == "stops":
        there = _methods(args.run, None)
        for method in args.methods or [m for m in picks.LLM_SR if m in there]:
            for task in picks.tasks(args.run, method, args.release):
                if args.index in (None, task.index):
                    for line in picks.stopped_early(task):
                        print(json.dumps({"entry": task.entry("")} | line), flush=True)
    elif args.command == "effort":
        rows = [
            forecast.effort(task)
            for method in _methods(args.run, args.methods)
            for task in picks.tasks(args.run, method, args.release)
        ]
        table = csv.DictWriter(sys.stdout, rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    else:
        for row in forecast.answer_all(args.models, args.handout, args.output):
            print("{entry} {packet}: {failed} of {requested} failed".format(**row))


if __name__ == "__main__":
    main()
