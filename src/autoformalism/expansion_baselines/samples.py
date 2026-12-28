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

LLM-SR throws the coefficients of its fits away, and a new fit of thousands of programs
would take hours. So a first look at a few rows comes before the fit
(``screen_programs``), and only what passes it is fitted and tried at many rows
(``forecast_obstacle``). LLM-SR is charged with all looks and with the fit of the
program it keeps. The fit of a program that is passed over only repeats what the search
has done and been charged with, so it does not count twice.

A few programs use names that our list of allowed names refuses, so they cannot run
here. None of them is dropped silently: if one is better than the program to keep, a
person reads it, and what they found is in ``READ_BY_HAND``.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autoformalism.expansion_baselines import processor
from autoformalism.rebuttal.llm_sr_driver import recover_picks
from autoformalism.rebuttal.llm_sr_programs import (
    READS_LATER_ROWS,
    ProgramRefused,
    check_program,
    forecast_obstacle,
    screen_programs,
)
from autoformalism.rebuttal.llm_sr_upstream import build_specification

BATCH = 50  # programs per process in the first look
READ_BY_HAND = (
    Path(__file__).resolve().parents[3]
    / "configs/expansion_baselines/llm_sr_read_by_hand.json"
)


class RefusedHere(RuntimeError):
    """A program that ran in LLM-SR's own evaluator does not run in ours."""


def read_by_hand() -> dict[str, str]:
    """What a person found in programs that our list refuses, by digest."""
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


@dataclass(frozen=True)
class Fitted:
    """A sample with LLM-SR's own fit, and why it cannot be computed in a forecast."""

    record: dict
    equation: str | None
    obstacle: str | None
    fit_seconds: float
    look_seconds: float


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
    _fits: dict[int, Fitted] = field(default_factory=dict)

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
            if order not in self._looks:
                self._look(ranked[place:])
            obstacle, spent = self._looks[order]
            seconds += spent
            if isinstance(obstacle, ProgramRefused):
                unread.append(f"{order} ({obstacle}; {digest(sample)})")
                continue
            if obstacle is None:
                one = self._fitted(sample)
                obstacle, seconds = one.obstacle, seconds + one.look_seconds
            if obstacle is not None:
                over.append(obstacle)
                continue
            if unread:
                raise RefusedHere(
                    f"{self.folder}: our list refuses {len(unread)} programs that "
                    f"are better than sample {order}: {'; '.join(unread)}"
                )
            ahead = sum(said == READS_LATER_ROWS for said in over)
            return Kept(
                sample=order,
                score=float(sample["score"]),
                record=one.record,
                equation=one.equation,
                ahead=ahead,
                stops=len(over) - ahead,
                best_score=float(ranked[0]["score"]),
                seconds=seconds + one.fit_seconds,
            )
        if unread:
            raise RefusedHere(f"{self.folder}: our list refuses {'; '.join(unread)}")
        return None

    def audit(self, count: int) -> dict:
        """Fit some programs that the first look rejected, drawn at random.

        The first look has no fitted coefficients, so it could reject a program that is
        usable with them. This says how often it did among the programs that are better
        than the one to keep.
        """
        kept = self.best()
        ranked = self.ranked()[: kept.passed_over if kept else 0]
        over = [s for s in ranked if s["sample_order"] not in self._fits]
        some = random.Random(0).sample(over, min(count, len(over)))
        usable = [s["sample_order"] for s in some if not self._fitted(s).obstacle]
        return {
            "kept": kept and kept.sample,
            "rejected_without_a_fit": len(over),
            "fitted_now": len(some),
            "usable_after_all": usable,
        }

    def _look(self, coming: Sequence[dict]) -> None:
        """A first look at the next samples, up to the first without an obstacle."""
        new = [s for s in coming if s["sample_order"] not in self._looks][:BATCH]
        before, known, table = processor.used(), read_by_hand(), self.table
        _, names = build_specification(table.description, table.channels, self.output)
        found, programs = {}, {}
        for sample in new:
            number = sample["sample_order"]
            try:
                programs[number] = check_program(sample["function"], tuple(names))
            except ProgramRefused as refusal:
                found[number] = known.get(digest(sample), refusal)
        if programs:
            said = screen_programs(
                list(programs.values()), table.values, table.rows, table.look_at()
            )
            found |= dict(zip(programs, said, strict=False))  # up to the first without
        each = (processor.used() - before) / len(found)
        self._looks |= {number: (obstacle, each) for number, obstacle in found.items()}

    def _fitted(self, sample: dict) -> Fitted:
        """LLM-SR's own fit of a sample, and the close look."""
        number, table = sample["sample_order"], self.table
        if number in self._fits:
            return self._fits[number]
        times = [processor.used()]
        found = recover_picks(
            picks={self.output: {**sample, "score": float(sample["score"])}},
            channels=table.channels,
            targets=(self.output,),
            description=table.description,
            values=table.values,
            labels=table.labels[:, [table.targets.index(self.output)]],
            rows=table.rows,
        )
        times.append(processor.used())
        # It ran in LLM-SR's own evaluator, so what fails here is ours.
        if found.refused:
            raise RefusedHere(f"{self.folder}, sample {number}: {found.refused[0]}")
        equation, obstacle = found.equations.get(self.output), None
        if equation is None:
            try:
                obstacle = forecast_obstacle(
                    *found.programs[self.output],
                    table.values,
                    table.rows,
                    table.look_at(closely=True),
                )
            except ProgramRefused as refusal:
                said = f"{self.folder}, sample {number}: {refusal}"
                raise RefusedHere(said) from refusal
        times.append(processor.used())
        fit, look = np.diff(times).tolist()
        self._fits[number] = Fitted(
            found.records[self.output], equation, obstacle, fit, look
        )
        return self._fits[number]
