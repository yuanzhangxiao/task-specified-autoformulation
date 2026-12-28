"""LLM-SR's best program that can be computed in a forecast.

LLM-SR hands a program all rows of all runs at once and scores it against rates of
change that are central differences, so every label holds a piece of the next sample. A
program that looks at later rows fits such labels better, and it is useless in a
forecast. The project lead decided on 28 December 2026, before the searches, that LLM-SR
then keeps the best program that can be computed in a forecast.

The samples of a search are taken in the order of LLM-SR's own scores. As in a forecast,
a program gets one run, and of that run the rows up to some row. It is passed over if it
does not run there, if its value is not finite, or if later rows of the run change that
value. Accuracy plays no part. The program that every search starts from can always be
computed, so there is always one to keep.

LLM-SR throws the coefficients of its fits away, and a new fit of thousands of programs
would take hours. So a first look at a few rows comes before the fit
(``screen_programs``), and only what passes it is fitted and tried at every row
(``forecast_obstacle``). All of this is processor time that LLM-SR needs for its model,
and it counts as such.

A few programs use names that our list of allowed names refuses, so they cannot run
here. None of them is dropped silently: if one is better than the program to keep, a
person reads it, and what they found is in ``READ_BY_HAND``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autoformalism.expansion_baselines import processor
from autoformalism.rebuttal.llm_sr_driver import recover_picks
from autoformalism.rebuttal.llm_sr_programs import (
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

    def look_at(self) -> list[list[int]]:
        """The rows of every run at which the first look tries a program.

        They are the first three, the middle, and the last row before the largest change
        of every input: a program that reads one row ahead shows itself there, though an
        input is constant elsewhere.
        """
        found, start = [], 0
        inputs = [i for i, c in enumerate(self.channels) if c not in self.targets]
        for rows in self.rows:
            change = np.abs(np.diff(self.values[start : start + rows, inputs], axis=0))
            before = {int(c.argmax()) for c in change.T if c.max() > 0}
            found.append(sorted({*range(min(3, rows)), rows // 2, *before}))
            start += rows
        return found


@dataclass(frozen=True)
class Kept:
    """The program that one search hands over, with LLM-SR's own fit."""

    sample: int
    score: float
    record: dict
    equation: str | None  # if it is an equation of the present values
    passed_over: int  # better samples that cannot be computed in a forecast
    best_score: float  # of all samples, also of those
    seconds: float  # processor time of the looks and fits that led to it


@dataclass
class Search:
    """The samples of one output, in the order of their scores.

    Every sample is looked at once, also if the search is read at several moments. The
    seconds are remembered, so that each reading is charged with all it needs.
    """

    folder: Path
    output: str
    table: Table
    _ranked: list[dict] | None = None
    _looks: dict[int, tuple[str | ProgramRefused | None, float]] = field(
        default_factory=dict
    )
    _fits: dict[int, tuple[str | dict, float]] = field(default_factory=dict)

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
        ranked, seconds, unread = self.ranked(last), 0.0, []
        for place, sample in enumerate(ranked):
            order = sample["sample_order"]
            if order not in self._looks:
                self._look(ranked[place:])
            obstacle, spent = self._looks[order]
            seconds += spent
            if isinstance(obstacle, ProgramRefused):
                unread.append(f"{order} ({obstacle}; {digest(sample)})")
                continue
            if obstacle is not None:
                continue
            found, spent = self._fitted(sample)
            seconds += spent
            if isinstance(found, dict):
                if unread:
                    raise RefusedHere(
                        f"{self.folder}: our list refuses {len(unread)} programs that "
                        f"are better than sample {order}: {'; '.join(unread)}"
                    )
                record, equation = found["record"], found["equation"]
                best = float(ranked[0]["score"])
                score = float(sample["score"])
                return Kept(order, score, record, equation, place, best, seconds)
        if unread:
            raise RefusedHere(f"{self.folder}: our list refuses {'; '.join(unread)}")
        return None

    def obstacles(self, last: int | None = None) -> list[tuple[int, str]]:
        """The samples that were passed over so far, and why."""
        why = {n: str(said) for n, (said, _) in self._looks.items() if said}
        why |= {n: said for n, (said, _) in self._fits.items() if isinstance(said, str)}
        return [
            (s["sample_order"], why[s["sample_order"]])
            for s in self.ranked(last)
            if s["sample_order"] in why
        ]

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

    def _fitted(self, sample: dict) -> tuple[str | dict, float]:
        """LLM-SR's own fit of a sample and the look at every row, or what is wrong."""
        number, table = sample["sample_order"], self.table
        if number not in self._fits:
            before = processor.used()
            found = recover_picks(
                picks={self.output: {**sample, "score": float(sample["score"])}},
                channels=table.channels,
                targets=(self.output,),
                description=table.description,
                values=table.values,
                labels=table.labels[:, [table.targets.index(self.output)]],
                rows=table.rows,
            )
            if found.refused:  # it ran in LLM-SR's own evaluator, so this is ours
                raise RefusedHere(f"{self.folder}, sample {number}: {found.refused[0]}")
            equation = found.equations.get(self.output)
            obstacle = None
            if equation is None:
                program, parameters = found.programs[self.output]
                try:
                    obstacle = forecast_obstacle(
                        program, parameters, table.values, table.rows
                    )
                except ProgramRefused as refusal:
                    raise RefusedHere(
                        f"{self.folder}, sample {number}: {refusal}"
                    ) from refusal
            record = {"record": found.records[self.output], "equation": equation}
            self._fits[number] = obstacle or record, processor.used() - before
        return self._fits[number]
