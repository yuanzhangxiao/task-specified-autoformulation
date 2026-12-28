"""LLM-SR's best program that can be computed in a forecast.

LLM-SR hands a program all rows of all runs at once and scores it against rates of
change that are central differences, so every label holds a piece of the next sample. A
program that looks at later rows fits such labels better, and it is useless in a
forecast. The project lead decided on 28 December 2026, before the searches, that LLM-SR
then keeps the best program that can be computed in a forecast.

The samples of a search are taken in the order of LLM-SR's own scores. As in a forecast,
a program gets one run, and of that run the rows up to some row. Copies of that row
follow, because LLM-SR always hands a program a long table, and some programs need one:
a delay of five rows stops on four. A program is passed over if it does not run, if a
value is not finite, or if the true later rows would change a value. Accuracy plays no
part. The program that every search starts from can always be computed, so there is
always one to keep.

LLM-SR throws the coefficients of its fits away, and some look ahead only with certain
coefficients. So a first look at a few rows comes before any fit (``screen_programs``).
It rejects a program only if several sets of coefficients all show an obstacle. What
passes it is fitted and tried at many rows (``close_look``). LLM-SR is charged with all
looks and with the fit of the program it keeps. The fit of a program that is passed over
only repeats what the search has done and been charged with, so it does not count twice.

A few programs do not run here although they ran in LLM-SR's own evaluator, most of them
because our list of allowed names refuses a name. None is dropped silently: if one is
better than the program to keep, a person reads it, and what they found is in
``READ_BY_HAND``.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.llm_sr_driver import recover_picks
from autoformalism.rebuttal.llm_sr_programs import (
    READS_LATER_ROWS,
    CheckedProgram,
    CloseLook,
    ProgramRefused,
    check_program,
    close_look,
    screen_programs,
)
from autoformalism.rebuttal.llm_sr_upstream import build_specification

BATCH = 50  # programs per process in the first look
JOBS = 1  # programs that are fitted at the same time; the charge does not depend on it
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

    @property
    def padding(self) -> int:
        """How many copies of the present row follow the rows so far: one run."""
        return max(self.rows)

    def look_at(self, closely: bool = False) -> list[list[int]]:
        """Up to which rows a program is tried on every run.

        The first look takes the first three, the middle, and the last row before the
        largest change of every input: a program that reads one row ahead shows itself
        there, though an input is constant elsewhere. The close look takes the first
        five, every tenth, and the rows before the five largest changes.
        """
        found, start = [], 0
        inputs = [i for i, c in enumerate(self.channels) if c not in self.targets]
        for rows in self.rows:
            change = np.abs(np.diff(self.values[start : start + rows, inputs], axis=0))
            order = np.argsort(-change, axis=0, kind="stable")[: 5 if closely else 1]
            before = {
                int(row)
                for column in range(len(inputs))
                for row in order[:, column]
                if change[row, column] > 0
            }
            if closely:
                usual = {*range(min(5, rows)), *range(0, rows, 10), rows - 1}
            else:
                usual = {*range(min(3, rows)), rows // 2}
            found.append(sorted(usual | before))
            start += rows
        return found


@dataclass(frozen=True)
class Kept:
    """The program that one search hands over, with LLM-SR's own fit."""

    sample: int
    score: float
    record: dict
    equation: str | None  # if it is an equation of the present values
    ahead: int  # better samples that read later rows
    stops: int  # better samples that do not run on a single run
    best_score: float  # of all samples, also of those
    seconds: float  # processor time of all looks and of its own fit

    @property
    def passed_over(self) -> int:
        """Better samples that cannot be computed in a forecast."""
        return self.ahead + self.stops


@dataclass
class Search:
    """The samples of one output, in the order of their scores.

    Every sample is looked at once, also if the search is read at several moments. The
    seconds are remembered, so that each reading is charged in full.
    """

    folder: Path
    output: str
    table: Table
    _ranked: list[dict] | None = None
    _looks: dict[int, tuple[str | ProgramRefused | None, float]] = field(
        default_factory=dict
    )
    _close: dict[int, CloseLook | ProgramRefused] = field(default_factory=dict)
    _records: dict[int, tuple[dict, str | None]] = field(default_factory=dict)

    def ranked(self, last: int | None = None) -> list[dict]:
        """Samples with a score, best first; equal scores in the order of their files.

        With ``last`` only samples up to that number, as if the search had ended there.
        """
        if self._ranked is None:
            found = []
            for path in sorted((self.folder / "samples").glob("samples_*.json")):
                try:
                    sample = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                score = sample.get("score")
                if isinstance(score, (int, float)) and np.isfinite(score):
                    found.append(sample)
            self._ranked = sorted(found, key=lambda s: -s["score"])
        if last is None:
            return self._ranked
        return [s for s in self._ranked if s["sample_order"] <= last]

    def best(self, last: int | None = None) -> Kept | None:
        """The best sample that can be computed in a forecast; None without a sample."""
        ranked, seconds, unread, over = self.ranked(last), 0.0, [], []
        for place, sample in enumerate(ranked):
            order = sample["sample_order"]
            found, spent = self._first(ranked[place:])
            seconds += spent
            if found is None:
                found = self._closely(ranked[place:])
            if isinstance(found, ProgramRefused):
                unread.append(f"{order} ({found}; {digest(sample)})")
                continue
            if isinstance(found, CloseLook):
                close, seconds = found, seconds + found.look_seconds
                found = close.obstacle
            if found is not None:
                over.append(found)
                continue
            if unread:
                raise RefusedHere(
                    f"{self.folder}: {len(unread)} programs that are better than "
                    f"sample {order} do not run here: {'; '.join(unread)}"
                )
            record, equation = self._record(sample)
            ahead = sum(said == READS_LATER_ROWS for said in over)
            return Kept(
                sample=order,
                score=float(sample["score"]),
                record=record,
                equation=equation,
                ahead=ahead,
                stops=len(over) - ahead,
                best_score=float(ranked[0]["score"]),
                seconds=seconds + close.fit_seconds,
            )
        if unread:
            raise RefusedHere(f"{self.folder}: do not run here: {'; '.join(unread)}")
        return None

    def audit(self, count: int) -> dict:
        """Fit some programs that the first look rejected, drawn at random.

        The first look has no fitted coefficients, so it could reject a program that is
        usable with them. This says how often it did among the programs that are better
        than the one to keep.
        """
        kept = self.best()
        ranked = self.ranked()[: kept.passed_over if kept else 0]
        over = [s for s in ranked if s["sample_order"] not in self._close]
        some = random.Random(0).sample(over, min(count, len(over)))
        self._fit(some)
        looks = {s["sample_order"]: self._close[s["sample_order"]] for s in some}
        lost = [n for n, k in looks.items() if isinstance(k, ProgramRefused)]
        good = [n for n, k in looks.items() if n not in lost and k.obstacle is None]
        return {
            "kept": kept and kept.sample,
            "rejected_without_a_fit": len(over),
            "fitted_now": len(some),
            "usable_after_all": good,
            "do_not_run_here": lost,
        }

    # ------------------------------------------------------------------ the looks
    def _first(
        self, coming: Sequence[dict]
    ) -> tuple[str | ProgramRefused | None, float]:
        """The first look at the next sample, taken together with some after it."""
        number = coming[0]["sample_order"]
        if number not in self._looks:
            new = [s for s in coming if s["sample_order"] not in self._looks][:BATCH]
            known, table, spent = read_by_hand(), self.table, 0.0
            found, programs = {}, {}
            for sample in new:
                if text := known.get(digest(sample)):
                    found[sample["sample_order"]] = text
                    continue
                try:
                    programs[sample["sample_order"]] = self._checked(sample)
                except ProgramRefused as refusal:
                    found[sample["sample_order"]] = refusal
            if programs:
                said, spent = screen_programs(
                    list(programs.values()), table.values, table.rows, table.look_at()
                )
                found |= dict(zip(programs, said, strict=True))
            self._looks |= {n: (said, spent / len(new)) for n, said in found.items()}
        return self._looks[number]

    def _closely(self, coming: Sequence[dict]) -> CloseLook | ProgramRefused:
        """The close look at the next sample, and ahead of time at some after it."""
        number = coming[0]["sample_order"]
        if number not in self._close:
            wanted: list[dict] = []
            for place, sample in enumerate(coming):
                if len(wanted) == JOBS:
                    break
                if (
                    self._first(coming[place:])[0] is None
                    and sample["sample_order"] not in self._close
                ):
                    wanted.append(sample)
            self._fit(wanted)
        return self._close[number]

    def _fit(self, wanted: Sequence[dict]) -> None:
        """LLM-SR's own fit of some samples, each with the close look, in parallel."""
        table = self.table
        label = table.labels[:, table.targets.index(self.output)]
        rows = table.look_at(closely=True)

        def one(sample: dict) -> CloseLook | ProgramRefused:
            try:
                program = self._checked(sample)
                return close_look(program, table.values, table.rows, rows, label=label)
            except ProgramRefused as refusal:  # it matters only if the walk gets here
                return refusal

        with ThreadPoolExecutor(max_workers=JOBS) as pool:
            found = list(pool.map(one, wanted))
        numbers = [sample["sample_order"] for sample in wanted]
        self._close |= dict(zip(numbers, found, strict=True))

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
            if tuple(record["parameters"]) != self._close[number].parameters:
                why = found.refused or "two fits of it differ"
                raise RefusedHere(f"{self.folder}, sample {number}: {why}")
            self._records[number] = record, found.equations.get(self.output)
        return self._records[number]

    def _checked(self, sample: dict) -> CheckedProgram:
        table = self.table
        _, names = build_specification(table.description, table.channels, self.output)
        return check_program(sample["function"], tuple(names))
