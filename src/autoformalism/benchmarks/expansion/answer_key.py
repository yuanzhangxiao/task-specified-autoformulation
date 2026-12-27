"""Check the custodian's files as strictly as a submission.

Every error is measured against the answer key, so a faulty key still gives a plausible
score. The truth therefore has to pass the check that a forecast passes, and the files
of a study have to belong together: one answer per requested slot, one private name and
one role per event, the packet and the phase of the request, and error scales from the
clean version of exactly the fitting events that the learner received.

A fault found here is the custodian's, never a method's. It stops the scoring and says
what is wrong; no partial score is returned.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isclose
from typing import TYPE_CHECKING

import numpy as np

from autoformalism.benchmarks.expansion.submission import Contract, check

if TYPE_CHECKING:
    from autoformalism.benchmarks.expansion.release import Packet

ROLES = ("forecast", "challenge", "control")
SAME = ("trajectory_id", "time", "external_inputs", "auxiliaries", "fixed_covariates")


class KeyFault(ValueError):
    """The custodian's files are wrong or do not belong together."""


@dataclass(frozen=True)
class Answer:
    """The truth for one requested event."""

    event: str  # private name
    role: str
    schedule: Mapping
    targets: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class Key:
    """A checked answer key from :func:`verify`; the scorer takes no other."""

    packet: str
    phase: str
    contract: Contract
    answers: Mapping[str, Answer]  # by slot, in the order of the request

    @property
    def names(self) -> dict[str, str]:
        """Private event name of every slot."""
        return {slot: a.event for slot, a in self.answers.items()}


def _names(what: str, found: list, expected: Iterable[str]) -> list[str]:
    """Names that occur twice, are missing, or were never expected."""
    counts, expected = Counter(found), list(expected)
    faults = [f"answers {what} {k} {n} times" for k, n in counts.items() if n > 1]
    faults += [f"has no answer for {what} {k}" for k in expected if k not in counts]
    unknown = [k for k in counts if k not in expected]
    return faults + [f"answers the unknown {what} {k}" for k in unknown]


def _curves(contract: Contract, rows: list[Mapping]) -> tuple[dict, list[str]]:
    """The true curves, judged like a forecast, with starts that agree exactly."""
    found = check(
        contract,
        {
            r["slot"]: {"time": contract.clocks[r["slot"]], "targets": r["targets"]}
            for r in rows
        },
    )
    curves, faults = {}, []
    for r in rows:
        slot, truth = r["slot"], found.events[r["slot"]]
        curves[slot] = truth.targets
        start = contract.starts[slot]
        moved = [k for k, y in truth.targets.items() if y[0] != start[k]]
        if not truth.valid:
            faults.append(f"event {r['event']}: {truth.reason}")
        elif moved:
            faults.append(f"event {r['event']}: {moved[0]} starts beside the request")
    return curves, faults


def verify(
    request: Mapping,
    task: Mapping,
    key: object,
    *,
    packet: str,
    phase: str,
    roles: Mapping[str, str],
) -> Key:
    """Check a key against its request, its task and the declared roster.

    ``roles`` maps every private event name to its role. It comes from the design file
    and not from the key, so the two have to agree.
    """

    def refuse(*faults: str) -> KeyFault:
        return KeyFault(f"{packet}: the answer key {'; '.join(faults)}")

    try:
        contract = Contract.from_request(request, task)
    except (KeyError, TypeError, ValueError) as error:
        raise KeyFault(f"{packet}: the request is faulty: {error}") from error
    if request["packet"] != packet:
        raise KeyFault(f"{packet}: the request names packet {request['packet']}")
    if not isinstance(roles, Mapping) or set(roles.values()) - set(ROLES):
        raise KeyFault(f"{packet}: every event needs one of the roles {ROLES}")
    if "forecast" not in roles.values():
        raise KeyFault(f"{packet}: no event to score")

    if not isinstance(key, Mapping) or key.keys() != {"packet", "phase", "answers"}:
        raise refuse("holds exactly a packet, a phase and answers")
    rows, fields = key["answers"], {"slot", "event", "targets"}
    if not isinstance(rows, list | tuple) or not all(
        isinstance(r, Mapping)
        and r.keys() == fields
        and all(isinstance(r[k], str) and r[k].strip() for k in ("slot", "event"))
        for r in rows
    ):
        raise refuse("needs a slot, an event name and targets in every answer")
    faults = []
    if key["packet"] != packet:
        faults.append(f"names packet {key['packet']}")
    if key["phase"] != phase:
        faults.append(f"is for phase {key['phase']}, not for {phase}")
    faults += _names("slot", [r["slot"] for r in rows], contract.clocks)
    faults += _names("event", [r["event"] for r in rows], roles)
    if faults:
        raise refuse(*faults)
    curves, faults = _curves(contract, rows)
    if faults:
        raise refuse(*faults)
    schedules = {r["slot"]: r["schedule"] for r in request["batch"]}
    events = {r["slot"]: r["event"] for r in rows}
    return Key(
        packet,
        phase,
        contract,
        {
            slot: Answer(events[slot], roles[events[slot]], schedule, curves[slot])
            for slot, schedule in schedules.items()
        },
    )


def clean_rows(packet: Packet, clean: Packet) -> list[dict]:
    """Training rows for the error scales: the clean source of this very packet.

    Noise and thinning leave the prompt, the task, the event names, the inputs and the
    starts untouched, so all of them have to agree. Readings without noise have to be
    equal. For noisy readings the declared noise SD has to be the declared percentage
    of the clean SD. Without that, another law of the same system would pass.
    """

    def refuse(fault: str) -> KeyFault:
        return KeyFault(f"{packet.packet_id}: its clean packet {fault}")

    rows, sources = packet.train["rows"], clean.train["rows"]
    if clean.observation.get("percent") != 0 or any("observed" in r for r in sources):
        raise refuse("is noisy or thinned; scales need the clean fitting events")
    if (packet.prompt, packet.task) != (clean.prompt, clean.task):
        raise refuse("presents another task")
    if len(rows) != len(sources) or any(
        a[k] != b[k] for a, b in zip(rows, sources, strict=True) for k in SAME
    ):
        raise refuse("holds other fitting events")
    percent = packet.observation["percent"]
    for name in clean.train["rows"][0]["targets"]:
        source = [np.asarray(b["targets"][name], float) for b in sources]
        found = [np.asarray(a["targets"][name], float) for a in rows]
        if any(y[0] != x[0] for y, x in zip(found, source, strict=True)):
            raise refuse(f"has other starts of {name}")
        if percent:
            declared = packet.observation["target_sd"][name]
            expected = float(np.concatenate(source).std()) * percent / 100
            if not isclose(declared, expected, rel_tol=1e-9):
                raise refuse(f"does not have the declared noise scale of {name}")
            continue
        for a, y, x in zip(rows, found, source, strict=True):
            if not np.array_equal(y, x[np.asarray(a.get("observed", [True] * len(x)))]):
                raise refuse(f"has other readings of {name}")
    return sources
