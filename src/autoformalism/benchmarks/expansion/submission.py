"""Check a complete submission before anything is scored.

A shape can look right on a curve that cannot exist, so validity comes first. The
check needs only what a method already has: the request (clocks, commanded inputs and
declared starts) and the task (channels and value constraints). A method can run it
before submitting, and the result says nothing about the truth.

An event is valid if it holds exactly the declared channels, one number per clock
time, the clock of its request, its declared start, and values that respect the
declared constraint at every sampled time. Nothing is repaired, clipped or filled
in. A missing or invalid event stays on the roster as a failure. A complete curve
that breaks its start or its constraint keeps its numbers, so that a raw error can be
reported beside the failure, never instead of it.

A method marks a forecast with ``fallback`` if it does not come from its own model, for
example because the model diverged and the start was held instead. Such an event has
failed, however good its curve is: the comparison is one of models.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import isclose
from pathlib import Path
from typing import NamedTuple

import numpy as np

from autoformalism.research.formal_task import Task
from autoformalism.staged_topology import content_hash

FORMAT = "expansion-forecast-1"
STATUS = ("valid", "invalid", "failed", "missing")
START_ROUNDING = {"rel_tol": 1e-9, "abs_tol": 1e-12}  # for starts only
HISTORIES = {"inputs": "external_inputs", "auxiliaries": "auxiliaries"}
SCHEDULE = {"initial", "time", "inputs", "auxiliaries", "covariates"}
BREAKS = {  # literal constraints at the sampled times, without a tolerance
    "positive": lambda y: y <= 0,
    "nonnegative": lambda y: y < 0,
    "unspecified": lambda y: np.zeros(len(y), dtype=bool),
}


class Issue(NamedTuple):
    """One reason why an event is not valid."""

    code: str  # submission, malformed, channels, clock, values, start, domain, ...
    detail: str
    channel: str = ""


@dataclass(frozen=True)
class Contract:
    """What a complete submission has to contain. Public information only."""

    clocks: Mapping[str, np.ndarray]
    starts: Mapping[str, Mapping[str, float]]
    domains: Mapping[str, str]

    def __post_init__(self):
        """A faulty contract is our mistake and stops at once."""
        if not self.clocks or self.clocks.keys() != self.starts.keys():
            raise ValueError("a contract needs one clock and one start per event")
        if not self.domains or set(self.domains.values()) - set(BREAKS):
            raise ValueError("a contract needs known value constraints")
        for name, clock in self.clocks.items():
            if (
                np.ndim(clock) != 1
                or len(clock) < 2
                or not np.all(np.isfinite(clock))
                or not np.all(np.diff(clock) > 0)
            ):
                raise ValueError(f"{name}: the clock must be finite and must increase")
            if self.starts[name].keys() != self.domains.keys():
                raise ValueError(f"{name}: declared starts differ from the channels")
            for k, value in self.starts[name].items():
                if not np.isfinite(value) or BREAKS[self.domains[k]](np.array([value])):
                    raise ValueError(f"{name}: the declared start of {k} is not valid")

    @classmethod
    def from_request(cls, request: Mapping, task: Mapping) -> Contract:
        """Contract of one packet, from its request file and its task file.

        A slot is the digest of the packet, of the position in the request and of the
        schedule, so a repeated, reordered or edited schedule is noticed here. A request
        holds nothing beyond that, so an event name, a role or an outcome is refused.
        Numbers are read as strictly as those of a method.
        """
        public, batch = Task.model_validate(task), {}
        if request.keys() != {"packet", "batch"}:
            raise ValueError("a request holds exactly a packet and a batch")
        for i, r in enumerate(request["batch"]):
            if r.keys() != {"slot", "schedule"} or r["schedule"].keys() != SCHEDULE:
                raise ValueError(f"slot {i} holds other fields than a schedule")
            slot, schedule = r["slot"], r["schedule"]
            if slot in batch:
                raise ValueError("a slot was requested twice")
            if slot != content_hash([request["packet"], i, schedule]):
                raise ValueError(f"slot {i} does not belong to its schedule")
            time, starts = schedule["time"], list(schedule["initial"].values())
            for what, values in (("the clock", time), ("a start", starts)):
                _, problem = plain_numbers(values, len(values))
                if problem:
                    raise ValueError(f"slot {i}: {what} {problem}")
            if set(schedule["covariates"]) != set(public.names("fixed_covariates")):
                raise ValueError(f"slot {i} has other covariates than the task")
            for supplied, role in HISTORIES.items():
                if set(schedule[supplied]) != set(public.names(role)):
                    raise ValueError(f"slot {i} has other {supplied} than the task")
                for name, values in schedule[supplied].items():
                    _, problem = plain_numbers(values, len(schedule["time"]))
                    if problem:
                        raise ValueError(f"slot {i}: {name} {problem}")
            batch[slot] = schedule
        return cls(
            {k: np.asarray(s["time"], float) for k, s in batch.items()},
            {k: dict(s["initial"]) for k, s in batch.items()},
            public.domains,
        )


@dataclass(frozen=True)
class Forecast:
    """The verdict on one requested event, with its curves if they are complete."""

    status: str
    issues: tuple[Issue, ...] = ()
    time: np.ndarray | None = None
    targets: Mapping[str, np.ndarray] = field(default_factory=dict)
    fallback: bool = False  # the method replaced its own model, so the event failed

    @property
    def valid(self) -> bool:
        return self.status == "valid"

    @property
    def reason(self) -> str:
        return "; ".join(f"{i.channel} {i.detail}".strip() for i in self.issues)


@dataclass(frozen=True)
class Submission:
    """Every requested event with its verdict, as returned by :func:`check`."""

    events: Mapping[str, Forecast]
    problems: tuple[str, ...] = ()  # faults of the submission as a whole
    method: str | None = None  # the name in the file, if it holds one

    def coverage(self) -> dict:
        """Counts with the request as the denominator."""
        found = Counter(f.status for f in self.events.values())
        return {
            "requested": len(self.events),
            **{s: found[s] for s in STATUS},
            "fallback": sum(f.fallback for f in self.events.values()),
        }

    def curve(self, event: str, channel: str) -> np.ndarray | None:
        """The curve of a valid event, and None for any other event.

        An invalid event can hold complete numbers, for example a curve that goes below
        zero, and so can a fallback. They serve a raw error only. Whatever reads a shape
        or a behaviour has to take its curves from here.
        """
        found = self.events[event]
        return found.targets[channel] if found.valid else None

    def renamed(self, events: Mapping, channels: Mapping) -> Submission:
        """The same verdicts under other event and channel names."""
        if events.keys() != self.events.keys() or len(set(events.values())) != len(
            events
        ):
            raise ValueError("event names must map one to one")
        return Submission(
            {
                events[k]: replace(
                    f,
                    targets={channels[c]: y for c, y in f.targets.items()},
                    issues=tuple(
                        i._replace(channel=channels.get(i.channel, i.channel))
                        for i in f.issues
                    ),
                )
                for k, f in self.events.items()
            },
            self.problems,
            self.method,
        )


# ------------------------------------------------------------------------- checks
def plain_numbers(values: object, size: int) -> tuple[np.ndarray | None, str]:
    """The values as floats, or why they are not ``size`` plain finite numbers.

    Types are read before any conversion, because converting a list would turn a
    Boolean between numbers into 0.0 or 1.0 without a trace.
    """
    if isinstance(values, np.ndarray) and values.dtype.kind not in "mM":
        values = values.tolist()  # dates and durations would turn into integers
    if not isinstance(values, list | tuple):
        return None, "is not a list of numbers"
    for i, v in enumerate(values):
        number = isinstance(v, int | float | np.integer | np.floating)
        if not number or isinstance(v, bool | np.bool_ | np.timedelta64):
            return None, f"holds a {type(v).__name__} at sample {i}"
    if len(values) != size:
        return None, f"has {len(values)} values for {size} times"
    try:
        array = np.array([float(v) for v in values])
    except OverflowError:
        return None, "holds a number beyond the floating-point range"
    bad = np.flatnonzero(~np.isfinite(array))
    if len(bad):
        return None, f"is not finite at {len(bad)} samples, first at {bad[0]}"
    return array, ""


def _physical(values: np.ndarray, start: float, domain: str, channel: str) -> list:
    """Faults of a complete curve: its declared start and its value constraint."""
    issues = []
    if not isclose(values[0], start, **START_ROUNDING):
        detail = f"starts at {values[0]:.12g} instead of {start:.12g}"
        issues.append(Issue("start", detail, channel))
    broken = int(BREAKS[domain](values).sum())
    if broken:
        detail = f"is not {domain} at {broken} samples, lowest {values.min():.6g}"
        issues.append(Issue("domain", detail, channel))
    return issues


def _event(contract: Contract, name: str, record: object) -> Forecast:
    """Judge one submitted event record. Content never raises."""

    def malformed(detail):
        return Forecast("invalid", (Issue("malformed", detail),))

    if not isinstance(record, Mapping):
        return malformed("the event is not an object")
    if "failed" in record:
        reason = record["failed"]
        if len(record) != 1 or not isinstance(reason, str) or not reason.strip():
            return malformed("a reported failure holds one reason and nothing else")
        return Forecast("failed", (Issue("failed", reason),))
    if not {"time", "targets"} <= record.keys() <= {"time", "targets", "fallback"}:
        return malformed("an event holds time, targets and optionally fallback")
    fallback, targets = record.get("fallback", False), record["targets"]
    if not isinstance(fallback, bool) or not isinstance(targets, Mapping):
        return malformed("targets must be an object and fallback a Boolean")

    clock, issues, curves = contract.clocks[name], [], {}
    time, problem = plain_numbers(record["time"], len(clock))
    if time is not None and not np.array_equal(time, clock):
        problem = "differs from the requested clock"
    if problem:
        issues.append(Issue("clock", f"time {problem}"))
    for k in sorted(set(map(str, targets)) - set(contract.domains)):
        issues.append(Issue("channels", "was not requested", k))
    for k in contract.domains:
        if k not in targets:
            issues.append(Issue("channels", "is missing", k))
            continue
        curves[k], problem = plain_numbers(targets[k], len(clock))
        if problem:
            issues.append(Issue("values", problem, k))
    if issues:
        return Forecast("invalid", tuple(issues), fallback=fallback)
    for k, y in curves.items():
        issues += _physical(y, contract.starts[name][k], contract.domains[k], k)
    status = "invalid" if issues else "valid"
    if fallback and not issues:
        status = "failed"
        issues = [Issue("fallback", "the forecast is not the method's own model")]
    return Forecast(status, tuple(issues), clock, curves, fallback)


def check(contract: Contract, submitted: object) -> Submission:
    """Judge every requested event of ``{event: record}``.

    A record is ``{"time": [...], "targets": {channel: [...]}}``, with ``"fallback":
    true`` if the method did not use its own model, or ``{"failed": reason}``. Both of
    the latter are failed events. An event that was never requested means that the
    submission answers another request, so the whole submission is refused.
    """
    problems = []
    if not isinstance(submitted, Mapping):
        problems.append("the submission is not an object of events")
    else:
        extra = sorted(str(k) for k in submitted if k not in contract.clocks)
        if extra:
            problems.append(f"{len(extra)} events were never requested ({extra[0]})")
    if problems:
        return refuse(contract, *problems)
    missing = Forecast("missing", (Issue("missing", "no forecast was submitted"),))
    return Submission(
        {
            k: _event(contract, k, submitted[k]) if k in submitted else missing
            for k in contract.clocks
        }
    )


def refuse(contract: Contract, *problems: str) -> Submission:
    """A submission that cannot be attributed: every requested event is invalid."""
    issues = tuple(Issue("submission", p) for p in problems)
    return Submission(
        {k: Forecast("invalid", issues) for k in contract.clocks}, problems
    )


# -------------------------------------------------------------------------- files
def unique(pairs: list) -> dict:
    """An object without repeated names; Python would keep the last one silently."""
    if len(dict(pairs)) != len(pairs):
        raise ValueError("a name occurs twice in one object")
    return dict(pairs)


def _integer(text: str) -> int | float:
    """Python refuses to read very long integers; such a value is just not finite."""
    return int(text) if len(text) < 400 else float(text)


def check_file(
    contract: Contract, path: Path, packet: str, method: str | None = None
) -> Submission:
    """Read and judge a submission file for one packet.

    The file holds ``{"format", "packet", "events"}`` and may name its ``"method"``. A
    repeated name or a wrong packet makes the file ambiguous, so it is refused as a
    whole. So is a file that names another method than the folder it lies in. Python
    writes NaN without complaint; such an event fails on its own. A folder, a pipe or a
    file that cannot be opened is a refused submission like any other.
    """
    if not path.is_file():
        return refuse(contract, "the submission is not a readable file")
    try:
        document = json.loads(
            path.read_text(), object_pairs_hook=unique, parse_int=_integer
        )
    except (OSError, ValueError, RecursionError) as error:
        return refuse(contract, f"unreadable submission: {error}")
    fields = {"format", "packet", "events"}
    if not isinstance(document, dict) or document.keys() - {"method"} != fields:
        return refuse(contract, f"a submission holds exactly {sorted(fields)}")
    named = document.get("method")
    if "method" in document and not isinstance(named, str):
        return refuse(contract, "the name of the method is not a text")
    if None not in (named, method) and named != method:
        return refuse(contract, f"the submission says that it comes from {named!r}")
    if (document["format"], document["packet"]) != (FORMAT, packet):
        return refuse(contract, "the submission names another format or packet")
    return replace(check(contract, document["events"]), method=named)
