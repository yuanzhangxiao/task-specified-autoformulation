"""Rank arguments for a supplied operation packet before nonlinear fitting.

A scalar parent has unknown intercept and input gains, plus fixed nonnegative
decay. Inputs are piecewise linear between samples. The pure choose() function
also accepts Evidence from a local linearization such as bridge.bank(...).data.
No solver, language service, evaluator or benchmark identifier is required.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.open_expansion import formula

from . import operations, policies, screen


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Scale(_Strict):
    center: float
    scale: float = Field(gt=0)


class Event(_Strict):
    time: list[float] = Field(min_length=2)
    inputs: dict[str, list[float]]
    targets: dict[str, list[float]]


class Suggestions(_Strict):
    first: str
    second: str
    third: str


class Request(_Strict):
    target: str = Field(min_length=1)
    decay: float = Field(ge=0)
    coordinates: dict[str, Scale] = Field(min_length=2)
    train: list[Event] = Field(min_length=1)
    operations: Suggestions
    pair: list[str] | None = None

    @model_validator(mode="after")
    def _aligned(self):
        keys = set(self.coordinates)
        if self.target in keys or "" in keys:
            raise ValueError("Use distinct external driver and target names")
        if self.pair is not None and (
            len(self.pair) != 2
            or len(set(self.pair)) != 2
            or not set(self.pair) <= keys
        ):
            raise ValueError("Expected two distinct driver names")
        for row in self.train:
            if set(row.inputs) != keys or set(row.targets) != {self.target}:
                raise ValueError(
                    "Event signals do not match the declared scalar parent"
                )
        return self


def choose(
    data: screen.Evidence, proposals: Suggestions, pair: tuple[str, str] | None = None
) -> dict:
    """Retain the best two templates per operation and report tied driver pairs."""
    pairs = (
        [pair] if pair is not None else list(combinations(sorted(data.coordinates), 2))
    )
    streams = {k: [] for k in proposals.model_dump()}
    for p in pairs:
        bank = screen.Bank.make(data, p)
        for name, op in proposals.model_dump().items():
            ranked = policies.summarize(bank, op)
            # No timings in the returned object, so the same packet yields the
            # same candidates regardless of parallel scheduling and CPU speed.
            table = ranked["ranking"]
            choices = []
            if ranked["status"] == "ranked":
                offers = policies._offers(ranked, "shape", np.random.default_rng(0))
                by_key = {t["template"]: t["score"] for t in table}
                choices = [
                    {
                        "family": v["family"],
                        "argument": v["template"],
                        "score": by_key.get(v["template"]),
                    }
                    for v in offers
                    if v["template"]
                ]
            streams[name].append(
                {
                    "drivers": list(p),
                    "status": ranked["status"],
                    "choices": choices,
                    "templates": len(table),
                }
            )
    out = {}
    for name, group in streams.items():

        def value(q):
            return round(q["choices"][0]["score"], 12) if q["choices"] else -1

        group.sort(key=lambda row: -value(row))
        ties = (
            sum(value(r) == value(group[0]) for r in group)
            if group[0]["choices"]
            else 0
        )
        out[name] = {
            "operation": getattr(proposals, name),
            "top_pairs": ties,
            "status": "tied_pairs" if ties > 1 else group[0]["status"],
            "ranking": group,
        }
    return out


def nominate(packet: Request) -> dict:
    """Use only the caller's supplied training data and operation strings."""
    rows = [r.model_dump() for r in packet.train]
    slots = {k: packet.coordinates[k].model_dump() for k in sorted(packet.coordinates)}
    evidence = screen.intervals(rows, packet.target, slots, packet.decay)
    return choose(
        evidence, packet.operations, tuple(packet.pair) if packet.pair else None
    )


def run(source: Path, folder: Path) -> dict:
    request = Request.model_validate_json(source.read_bytes())
    files = [
        __file__,
        formula.__file__,
        operations.__file__,
        screen.__file__,
        policies.__file__,
    ]
    with _lock(folder):
        pin = locks.pin(
            folder,
            {"input": content_hash(request.model_dump())},
            {"code": content_hash([Path(p).read_text() for p in files])},
        )
        return locks.stage(folder, "arguments", pin, lambda: nominate(request))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.packet, args.directory), indent=2))
