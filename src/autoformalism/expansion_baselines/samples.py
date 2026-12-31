"""LLM-SR's best program that can be computed in a forecast.

LLM-SR hands a program all rows of all runs at once and scores it against rates of
change that are central differences, so every label holds a piece of the next sample. A
program that looks at later rows fits such labels better, and it is useless in a
forecast. The project lead decided on 28 December 2026, before the searches, that LLM-SR
then keeps the best program that can be computed in a forecast.

The samples of a search are taken in the order of LLM-SR's own scores. As in a forecast,
a program gets one run, and of that run the rows up to some row. Copies of that row
follow until the table is as long as LLM-SR's own, because some programs need that: a
delay of five rows stops on four. A program is passed over if it does not run, if a
value is not finite, or if the true later rows would change a value. Accuracy plays no
part. The first row of a run is not compared, because a difference between rows has
nothing before it there. The program that every search starts from can always be
computed, so there is always one to keep.

LLM-SR throws the coefficients of its fits away, and some programs look ahead only with
certain coefficients. So a program gets LLM-SR's own fit again before it is judged.
Programs with exactly the same score compute the same values, and one of them stands for
all: in a real search 5,275 better programs had 139 scores. LLM-SR is charged with all
looks and with the fit of the program it keeps. The other fits only repeat what the
search has done and been charged with.

A few programs do not run here although they ran in LLM-SR's own evaluator, most of them
because our list of allowed names refuses a name. None is dropped silently: if one is
better than the program to keep and no program with the same score runs, a person reads
it, and what they found is in ``READ_BY_HAND``.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

import numpy as np

from autoformalism.expansion_baselines import processor
from autoformalism.rebuttal.llm_sr_driver import recover_picks
from autoformalism.rebuttal.llm_sr_programs import (
    READS_LATER_ROWS,
    CheckedProgram,
    Look,
    ProgramRefused,
    check_program,
    look_at_program,
)
from autoformalism.rebuttal.llm_sr_upstream import build_specification

JOBS = 1  # programs that are fitted at the same time; the charge does not depend on it
SAME_LOSS = 1e-6  # how far a repeated fit may stray from the score, as a fraction
CLOCK = 30.0  # seconds of wall time after which LLM-SR stops an evaluation
FAIR = 25.0  # processor seconds; if a stopped one got fewer, its processor was busy
BEGUN = 0.3  # processor seconds of every evaluation that ran for so long
READ_BY_HAND = (
    Path(__file__).resolve().parents[3]
    / "configs/expansion_baselines/llm_sr_read_by_hand.json"
)


class RefusedHere(RuntimeError):
    """Programs that ran in LLM-SR's own evaluator do not run in ours."""


def read_by_hand() -> dict[str, str]:
    """What a person found in programs that do not run here, by digest."""
    known = json.loads(READ_BY_HAND.read_text(encoding="utf-8"))["programs"]
    return {digest: entry["obstacle"] for digest, entry in known.items()}


def digest(sample: dict) -> str:
    """The digest of a program's text."""
    return hashlib.sha256(sample["function"].encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Table:
    """What LLM-SR's searches of one task were given."""

    channels: tuple[str, ...]
    targets: tuple[str, ...]
    description: str
    values: np.ndarray
    labels: np.ndarray
    rows: tuple[int, ...]

    def look_at(self) -> list[list[int]]:
        """Up to which rows a program is tried on every run.

        They are the first five, every tenth, and the rows right before the five largest
        changes of every input: a program that reads one row ahead shows itself there,
        though an input is constant elsewhere.
        """
        found, start = [], 0
        inputs = [i for i, c in enumerate(self.channels) if c not in self.targets]
        for rows in self.rows:
            change = np.abs(np.diff(self.values[start : start + rows, inputs], axis=0))
            order = np.argsort(-change, axis=0, kind="stable")[:5]
            before = {
                int(row)
                for column in range(len(inputs))
                for row in order[:, column]
                if change[row, column] > 0
            }
            usual = {*range(min(5, rows)), *range(0, rows, 10), rows - 1}
            found.append(sorted(usual | before))
            start += rows
        return found


@dataclass(frozen=True)
class Walk:
    """What the way down one ranking found, and what it took in processor seconds."""

    scored: int  # samples with a score
    sample: int | None = None  # the one to keep, None if no program is usable
    score: float | None = None
    record: dict | None = None  # the program with LLM-SR's own fit
    equation: str | None = None  # if it is an equation of the present values
    ahead: int = 0  # better samples that read later rows
    stops: int = 0  # better samples that do not run on a single run
    first: dict | None = None  # LLM-SR's own first choice and what is wrong with it
    look_seconds: float = 0.0  # of all looks
    fit_seconds: float = 0.0  # of the fit of the program to keep
    repeated_seconds: float = 0.0  # of all other fits, which are not charged

    @property
    def passed_over(self) -> int:
        """Better samples that cannot be computed in a forecast."""
        return self.ahead + self.stops

    @property
    def seconds(self) -> float:
        """What LLM-SR is charged with."""
        return self.look_seconds + self.fit_seconds


@dataclass
class Search:
    """The samples of one output, in the order of their scores.

    A search can be read at any moment, given as the lines of its time log that count.
    The first line belongs to the program of the specification, sample 0. Line ``n``
    belongs to sample ``n``, because their counter leaves out sample 1. Every program is
    looked at once, and its seconds are remembered, so that each reading is charged in
    full.
    """

    folder: Path
    output: str
    table: Table
    _groups: list[list[dict]] | None = None  # samples of equal score, best first
    _looks: dict[int, Look | ProgramRefused] = field(default_factory=dict)  # by sample
    _rejected: dict[float, Look] = field(default_factory=dict)  # by score
    _records: dict[int, tuple[dict, str | None]] = field(default_factory=dict)

    @staticmethod
    def order(samples: Sequence[dict]) -> list[list[dict]]:
        """Samples with a score, best first; equal scores in the order given."""
        scored = [
            s
            for s in samples
            if isinstance(s.get("score"), (int, float)) and np.isfinite(s["score"])
        ]
        scored.sort(key=lambda s: -s["score"])
        return [list(group) for _, group in groupby(scored, key=lambda s: s["score"])]

    def groups(self, lines: int | None = None) -> list[list[dict]]:
        """Samples of equal score, best first, among the first lines of the time log."""
        if self._groups is None:
            found = []
            for path in sorted((self.folder / "samples").glob("samples_*.json")):
                try:
                    found.append(json.loads(path.read_text(encoding="utf-8")))
                except json.JSONDecodeError:
                    continue
            self._groups = self.order(found)
        if lines is None:
            return self._groups
        inside = [
            [s for s in group if s["sample_order"] <= lines and lines > 0]
            for group in self._groups
        ]
        return [group for group in inside if group]

    def walk(self, lines: int | None = None) -> Walk:
        """Down the ranking to the best sample that can be computed in a forecast."""
        groups = self.groups(lines)
        scored = sum(len(group) for group in groups)
        over, unread = {True: 0, False: 0}, []
        first, looks, repeated = None, 0.0, 0.0
        for place, group in enumerate(groups):
            if group[0]["score"] not in self._rejected:
                self._fit_ahead(groups[place:])
            sample, look = self._judged(group)
            if first is None:
                first = {
                    "sample": group[0]["sample_order"],
                    "score": float(group[0]["score"]),
                    "obstacle": look.obstacle if look else "it does not run here",
                }
            if look is None:
                unread += [f"{s['sample_order']} ({self._why(s)})" for s in group]
                continue
            looks += look.look_seconds
            if look.obstacle is not None:
                over[look.obstacle == READS_LATER_ROWS] += len(group)
                repeated += look.fit_seconds
                continue
            number = sample["sample_order"]
            if unread:
                raise RefusedHere(
                    f"{self.folder}: {len(unread)} programs that are better than "
                    f"sample {number} do not run here: {'; '.join(unread)}"
                )
            record, equation = self._record(sample)
            return Walk(
                scored=scored,
                sample=number,
                score=float(sample["score"]),
                record=record,
                equation=equation,
                ahead=over[True],
                stops=over[False],
                first=first,
                look_seconds=looks,
                fit_seconds=look.fit_seconds,
                repeated_seconds=repeated,
            )
        if unread:
            raise RefusedHere(f"{self.folder}: do not run here: {'; '.join(unread)}")
        return Walk(
            scored=scored,
            ahead=over[True],
            stops=over[False],
            first=first,
            look_seconds=looks,
            repeated_seconds=repeated,
        )

    def kept(self, number: int) -> tuple[dict, str | None]:
        """The program of a sample that a walk has kept, and its equation if any."""
        return self._records[number]

    def audit(self, count: int, lines: int | None = None) -> dict:
        """Fit some programs that were passed over because of another's look.

        One program stands for all with the same score. This draws some of the others at
        random and says how many of them are usable, which should be none.
        """
        walk, over = self.walk(lines), []
        for group in self.groups(lines):
            if walk.score is not None and group[0]["score"] <= walk.score:
                break
            over += [s for s in group if s["sample_order"] not in self._looks]
        some = random.Random(0).sample(over, min(count, len(over)))
        self._fit(some)
        looks = {s["sample_order"]: self._looks[s["sample_order"]] for s in some}
        lost = [n for n, k in looks.items() if isinstance(k, ProgramRefused)]
        return {
            "kept": walk.sample,
            "passed_over": walk.passed_over,
            "judged_by_another": len(over),
            "fitted_now": [s["sample_order"] for s in some],
            "usable_after_all": [
                n for n, k in looks.items() if n not in lost and k.obstacle is None
            ],
            "do_not_run_here": lost,
        }

    # ----------------------------------------------------------------- early stops
    def stopped_early(self) -> dict:
        """Evaluations that a busy processor may have cost their score, fitted again.

        LLM-SR stops an evaluation after 30 seconds of wall time and writes the sample
        down without a score, as if the program had failed. A search that has to share
        its processor loses samples in this way that would have had a score.
        """
        suspects, table = self._suspects(), self.table
        label = table.labels[:, table.targets.index(self.output)]
        rows: list[list[int]] = [[] for _ in table.rows]

        def score(sample: dict) -> float | None:
            try:
                look = look_at_program(
                    self._checked(sample), table.values, table.rows, rows, label=label
                )
            except ProgramRefused:  # it has no score for a reason of its own
                return None
            fair = look.fit_seconds < CLOCK and math.isfinite(look.loss)
            return -look.loss if fair else None

        with ThreadPoolExecutor(max_workers=JOBS) as pool:
            scores = list(pool.map(score, suspects))
        lost = [
            (s["sample_order"], found)
            for s, found in zip(suspects, scores, strict=True)
            if found is not None
        ]
        best = max((g[0]["score"] for g in self.groups()), default=-math.inf)
        return {
            "evaluations": len(self._files()),
            "suspected": len(suspects),
            "lost": len(lost),
            "better_than_the_best": [number for number, found in lost if found > best],
        }

    def _files(self) -> list[Path]:
        """The records of the samples in the order in which they were evaluated."""
        found = (self.folder / "samples").glob("samples_*.json")
        return sorted(found, key=lambda path: int(path.stem.split("_")[1]))

    def _suspects(self) -> list[dict]:
        """Samples without a score that took 30 seconds and got little of a processor.

        The time between the files of two samples is the evaluation of the second, and
        for the first of four answers also the request. So a program that fails on its
        own after a slow request is suspected too, and its fit tells.
        """
        files, found = self._files(), []
        lines = processor.read(self.folder / "processor.jsonl")
        written = [path.stat().st_mtime for path in files]
        for number in range(1, min(len(files), len(lines))):
            wall = written[number] - written[number - 1]
            if wall < CLOCK - 0.5 or not BEGUN <= lines[number]["seconds"] < FAIR:
                continue
            sample = json.loads(files[number].read_text(encoding="utf-8"))
            if sample.get("score") is None:
                found.append(sample)
        return found

    # ------------------------------------------------------------------ the looks
    def _judged(self, group: Sequence[dict]) -> tuple[dict | None, Look | None]:
        """The look at the first program of equal score that runs here, if one does."""
        if group[0]["score"] in self._rejected:
            return None, self._rejected[group[0]["score"]]
        for sample in group:
            if sample["sample_order"] not in self._looks:
                self._fit([sample])
            look = self._looks[sample["sample_order"]]
            if isinstance(look, Look):
                if look.obstacle is not None:
                    self._rejected[sample["score"]] = look
                return sample, look
        return None, None

    def _fit_ahead(self, groups: Sequence[Sequence[dict]]) -> None:
        """Fit the first programs of the next scores at the same time."""
        if JOBS == 1:
            return
        wanted = [
            group[0]
            for group in groups[: 3 * JOBS]
            if group[0]["score"] not in self._rejected
            and group[0]["sample_order"] not in self._looks
        ]
        self._fit(wanted[:JOBS])

    def _fit(self, wanted: Sequence[dict]) -> None:
        """LLM-SR's own fit of some samples, each with a look at what it can compute."""
        table, known = self.table, read_by_hand()
        label = table.labels[:, table.targets.index(self.output)]
        rows = table.look_at()

        def one(sample: dict) -> Look | ProgramRefused:
            if text := known.get(digest(sample)):
                return Look((), None, text, 0.0, 0.0)
            try:
                program = self._checked(sample)
                look = look_at_program(
                    program, table.values, table.rows, rows, label=label
                )
            except ProgramRefused as refusal:  # it matters only if the walk gets here
                return refusal
            score = -float(sample["score"])
            if abs(look.loss - score) > SAME_LOSS * abs(score):
                return ProgramRefused(
                    "its fit ends elsewhere here", f"{look.loss:.6g}, not {score:.6g}"
                )
            return look

        with ThreadPoolExecutor(max_workers=JOBS) as pool:
            found = list(pool.map(one, wanted))
        numbers = [sample["sample_order"] for sample in wanted]
        self._looks |= dict(zip(numbers, found, strict=True))

    def _record(self, sample: dict) -> tuple[dict, str | None]:
        """The program to keep as LLM-SR's campaign writes it, and as an equation."""
        number, table = sample["sample_order"], self.table
        if number not in self._records:
            found = recover_picks(
                picks={self.output: {**sample, "score": float(sample["score"])}},
                channels=table.channels,
                targets=(self.output,),
                description=table.description,
                values=table.values,
                labels=table.labels[:, [table.targets.index(self.output)]],
                rows=table.rows,
            )
            record = found.records.get(self.output, {"parameters": ()})
            if tuple(record["parameters"]) != self._looks[number].parameters:
                why = found.refused or "two fits of it differ"
                raise RefusedHere(f"{self.folder}, sample {number}: {why}")
            self._records[number] = record, found.equations.get(self.output)
        return self._records[number]

    def _why(self, sample: dict) -> str:
        return f"{self._looks[sample['sample_order']]}; {digest(sample)}"

    def _checked(self, sample: dict) -> CheckedProgram:
        table = self.table
        _, names = build_specification(table.description, table.channels, self.output)
        return check_program(sample["function"], tuple(names))
