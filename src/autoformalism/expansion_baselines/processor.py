"""Processor time of a search, written down after every finished piece of work.

A comparison at a common budget needs the state of a search at the moment when the
budget is used up. So every search appends one line per finished piece of work: what
it was, and the processor seconds since the line before. The time is that of this
process and of every child that has ended, so programs that run in their own process
count as well. Waiting for a language model costs none.

The lines hold differences, so a search that is resumed later simply continues them.
"""

from __future__ import annotations

import json
import resource
from pathlib import Path


def used() -> float:
    """Processor seconds of this process and of its children that have ended."""
    whom = (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
    return sum(r.ru_utime + r.ru_stime for r in map(resource.getrusage, whom))


class ProcessorLog:
    """Appends the time of one finished piece of work after the other."""

    def __init__(self, path: Path) -> None:
        self.path, self._last = path, used()

    def mark(self, **work) -> float:
        """Write the seconds since the last mark; the first counts from here."""
        now = used()
        seconds, self._last = now - self._last, now
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({**work, "seconds": round(seconds, 4)}) + "\n")
        return seconds


def read(path: Path) -> list[dict]:
    """The lines of a log; a last line that is still being written is left out."""
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")[:-1]
    return [json.loads(line) for line in lines]


def total(path: Path) -> float:
    """Processor seconds of a whole log."""
    return sum(line["seconds"] for line in read(path))
