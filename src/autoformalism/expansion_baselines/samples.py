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
import random
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

import numpy as np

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

    Every program is looked at once, also if the search is read at several moments. The
    seconds are remembered, so that each reading is charged in full.
    """

    folder: Path
    output: str
    table: Table
    _ranked: list[dict] | None = None
    _looks: dict[int, Look | ProgramRefused] = field(default_factory=dict)  # by sample
    _rejected: dict[float, Look] = field(default_factory=dict)  # by score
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
        ranked = self.ranked(last)
        groups = [list(g) for _, g in groupby(ranked, key=lambda s: s["score"])]
        seconds, over, unread = 0.0, {True: 0, False: 0}, []
        for place, group in enumerate(groups):
            if group[0]["score"] not in self._rejected:
                self._fit_ahead(groups[place:])
            sample, look = self._judged(group)
            if look is None:
                unread += [f"{s['sample_order']} ({self._why(s)})" for s in group]
                continue
            seconds += look.look_seconds
            if look.obstacle is not None:
                over[look.obstacle == READS_LATER_ROWS] += len(group)
                continue
            number = sample["sample_order"]
            if unread:
                raise RefusedHere(
                    f"{self.folder}: {len(unread)} programs that are better than "
                    f"sample {number} do not run here: {'; '.join(unread)}"
                )
            record, equation = self._record(sample)
            return Kept(
                sample=number,
                score=float(sample["score"]),
                record=record,
                equation=equation,
                ahead=over[True],
                stops=over[False],
                best_score=float(ranked[0]["score"]),
                seconds=seconds + look.fit_seconds,
            )
        if unread:
            raise RefusedHere(f"{self.folder}: do not run here: {'; '.join(unread)}")
        return None

    def audit(self, count: int) -> dict:
        """Fit some programs that were passed over because of another's look.

        One program stands for all with the same score. This draws some of the others at
        random and says how many of them are usable, which should be none.
        """
        kept = self.best()
        ranked = self.ranked()[: kept.passed_over if kept else 0]
        over = [s for s in ranked if s["sample_order"] not in self._looks]
        some = random.Random(0).sample(over, min(count, len(over)))
        self._fit(some)
        looks = {s["sample_order"]: self._looks[s["sample_order"]] for s in some}
        lost = [n for n, k in looks.items() if isinstance(k, ProgramRefused)]
        good = [n for n, k in looks.items() if n not in lost and k.obstacle is None]
        return {
            "kept": kept and kept.sample,
            "judged_by_another": len(over),
            "fitted_now": len(some),
            "usable_after_all": good,
            "do_not_run_here": lost,
        }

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
        wanted = [
            group[0]
            for group in groups[: 3 * JOBS]
            if group[0]["score"] not in self._rejected
            and group[0]["sample_order"] not in self._looks
        ]
        if wanted and JOBS > 1:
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
