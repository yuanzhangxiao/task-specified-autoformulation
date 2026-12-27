"""The folder of one study: write it once, and check that its files belong together.

    packets/<id>/                    learner files                        public
    requests/<id>.json               starts, clocks and commanded inputs  public
    submissions/<method>/<id>.json   what a method returns
    answers/<id>.json                the truth, private event names       custodian
    claims/<id>.json                 consequences and their yardsticks    custodian
    protocol.json                    registered methods, code, versions   public
    design.json                      packets, roles, sources and digests  custodian

``design.json`` binds the rest. For every packet it names the system, the outputs that
enter the error, their largest possible values, the phase, the role of every private
event, the packet with the clean fitting events and the digests of the request, the
answers, the claims and the protocol. A packet is named by the digest of its own
content. The digest of the design file therefore covers the whole study, and publishing
it commits the custodian to all of it.

``protocol.json`` holds the complete list of methods, fixed before any forecast, and
what built the study: commit, files and environment (see :mod:`provenance`). A method
that hands in nothing keeps its place with every event missing, and a method that was
not registered is refused.

Nothing is scored unless everything agrees. :func:`load` stops with a ``KeyFault``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.benchmarks.expansion import consequences, ranges, release, scoring
from autoformalism.benchmarks.expansion.accuracy import Fitting
from autoformalism.benchmarks.expansion.answer_key import (
    Key,
    KeyFault,
    clean_rows,
    one_system,
    training_faults,
    verify,
)
from autoformalism.benchmarks.expansion.events import differing
from autoformalism.benchmarks.expansion.release import publish
from autoformalism.benchmarks.expansion.submission import unique
from autoformalism.fitting.public_fitting import content_sha256
from scripts.benchmark_expansion import provenance

SEALED = ("requests", "answers", "claims")  # one file per packet
SOURCE = {"commit", "clean", "files", "environment"}
METHOD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
FAULTS = (  # what a malformed file can raise while it is read
    OSError,
    LookupError,
    TypeError,
    ValueError,
    AttributeError,
    ArithmeticError,
    RecursionError,
)
ENTRY = {
    "system",
    "family",
    "primary",
    "upper_bounds",
    "phase",
    "clean_packet",
    "roles",
    "sha256",
}


@dataclass(frozen=True)
class Question:
    """One claim with the traces that decide it. The yardstick needs no model."""

    claim: scoring.Claim
    reference: scoring.Trace
    yardstick: np.ndarray


@dataclass(frozen=True)
class Case:
    """One packet of a study with everything needed to score it, already checked."""

    packet: str
    system: str
    family: str
    primary: tuple[str, ...]
    key: Key
    fitting: Fitting
    questions: tuple[Question, ...]
    time_scale: float  # physical time per template unit, for thresholds in time
    upper_bounds: Mapping[str, float]  # for a count beside the score, see ranges


# --------------------------------------------------------------------------- writing
def claim_record(
    claim: scoring.Claim,
    output: str,
    reference: scoring.Trace,
    yardstick: np.ndarray,
    scale: float,
) -> dict:
    """One claim for the private file, with its public output name.

    The status of every reference is stored, so that a later change of the scoring
    code cannot silently alter which components count.
    """
    yardstick = np.asarray(yardstick, float)
    rows = scoring.describe(claim, reference, yardstick, scale)
    return consequences.as_json(claim) | {
        "output": output,
        "yardstick": yardstick.tolist(),
        "reference_status": {r["component"]: r["reference_status"] for r in rows},
    }


def enter(
    root: Path,
    *,
    system: str,
    family: str,
    primary: Sequence[str],
    clean_packet: str,
    roles: Mapping[str, str],
    request: Mapping,
    answers: Mapping,
    claims: Sequence[Mapping] = (),
    time_scale: float = 1.0,
    upper_bounds: Mapping[str, float] | None = None,
) -> dict:
    """Seal the three files of one packet and return its line of the design file."""
    name = request["packet"]
    tested = {
        "packet": name,
        "time_scale": float(time_scale),
        "claims": list(claims),
    }
    values = dict(zip(SEALED, (request, answers, tested), strict=True))
    values = json.loads(json.dumps(values, allow_nan=False))  # as read back on a resume
    for kind, value in values.items():
        seal(root / kind / f"{name}.json", value)
    return {
        "system": system,
        "family": family,
        "primary": list(primary),
        "upper_bounds": {k: float(v) for k, v in (upper_bounds or {}).items()},
        "phase": answers["phase"],
        "clean_packet": clean_packet,
        "roles": dict(roles),
        "sha256": {kind: content_sha256(value) for kind, value in values.items()},
    }


def roster(methods: Iterable[str]) -> list[str]:
    """The registered methods in one order. A name has to be a plain folder name."""
    names = list(methods)
    for n in names:
        if not isinstance(n, str) or not METHOD.fullmatch(n):
            raise ValueError(
                f"{n!r} is no method name: use letters, digits, dot, dash, underscore"
            )
    if not names or len({n.lower() for n in names}) != len(names):
        raise ValueError("register at least one method, and each of them once")
    return sorted(names)


def register(root: Path, design: Mapping[str, Mapping], methods: Iterable[str]) -> str:
    """Write the protocol and the design; return the digest that commits to the study.

    Every registered method gets its folder now, so that a hand-in that never arrives
    is an empty place and not an absence that nobody notices.
    """
    names = roster(methods)
    protocol = {"methods": names, "source": provenance.record()}
    seal(root / "protocol.json", protocol)
    digest = content_sha256(protocol)
    whole = {
        k: v | {"sha256": v["sha256"] | {"protocol": digest}} for k, v in design.items()
    }
    publish(root / "design.json", json.dumps(whole, indent=1) + "\n")
    for name in names:
        (root / "submissions" / name).mkdir(parents=True, exist_ok=True)
    return content_sha256(whole)


# --------------------------------------------------------------------------- reading
def read_json(path: Path) -> object:
    """Read a file whose objects name every field once."""
    return json.loads(path.read_text(), object_pairs_hook=unique)


def _sealed(path: Path, what: str, digest: str) -> dict:
    """A sealed file that is the one named in the design file."""
    try:
        read_json(path)
        value = read_seal(path)
    except FAULTS as error:
        raise KeyFault(f"{what} is unreadable: {error}") from error
    if content_sha256(value) != digest:
        raise KeyFault(f"{what} is not the one in the design file")
    return value


def protocol(root: Path) -> dict:
    """The registered methods and the code that built a study that was loaded."""
    return read_seal(root / "protocol.json")


def _protocol(root: Path, design: Mapping, same_code: bool) -> None:
    """One protocol for all packets, a usable roster and, if asked, the same code."""
    digests = {v["sha256"]["protocol"] for v in design.values()}
    if len(digests) != 1:
        raise KeyFault("the packets of a study have one protocol")
    value = _sealed(root / "protocol.json", "the protocol file", digests.pop())
    if not isinstance(value, dict) or value.keys() != {"methods", "source"}:
        raise KeyFault("the protocol file holds the methods and the source")
    try:
        usable = roster(value["methods"]) == value["methods"]
    except (TypeError, ValueError) as error:
        raise KeyFault(f"the protocol file has no usable roster: {error}") from error
    if not usable:
        raise KeyFault("the registered methods are not in their order")
    if not isinstance(value["source"], dict) or value["source"].keys() != SOURCE:
        raise KeyFault("the protocol file does not say which code built the study")
    changed = provenance.differences(value["source"]) if same_code else []
    if changed:
        more = f", and {len(changed) - 1} more" if len(changed) > 1 else ""
        raise KeyFault(f"the study was built by other code: {changed[0]}{more}")


def _packet(root: Path, name: str) -> release.Packet:
    """A learner packet whose training rows are complete and whose names are unique."""
    folder = root / "packets" / name
    try:
        for path in folder.glob("*.json"):
            read_json(path)
        packet = release.read_learner(folder)
        release.training_data(packet)
        return packet
    except FAULTS as error:
        raise KeyFault(f"{name}: unusable packet: {error}") from error


def _entry(name: str, entry: object) -> None:
    """The types of one design entry. Later steps can then rely on them."""

    def words(*values):
        return all(isinstance(v, str) and v.strip() for v in values)

    if not isinstance(entry, dict) or entry.keys() != ENTRY:
        raise KeyFault(f"{name}: a design entry holds exactly {sorted(ENTRY)}")
    primary, roles, digests = (entry[k] for k in ("primary", "roles", "sha256"))
    bounds = entry["upper_bounds"]
    if not words(*(entry[k] for k in ("system", "family", "phase", "clean_packet"))):
        raise KeyFault(f"{name}: system, family, phase and clean packet need names")
    if not isinstance(primary, list) or not primary or not words(*primary):
        raise KeyFault(f"{name}: the shared outputs are not its targets")
    if len(set(primary)) != len(primary):
        raise KeyFault(f"{name}: a shared output is listed twice")
    if not isinstance(bounds, dict) or not all(
        isinstance(v, int | float) and not isinstance(v, bool) and isfinite(v)
        for v in bounds.values()
    ):
        raise KeyFault(f"{name}: an upper bound is a finite number")
    if not isinstance(roles, dict) or not words(*roles, *roles.values()):
        raise KeyFault(f"{name}: every event needs a name and a role")
    needed = {*SEALED, "protocol"}
    if (
        not isinstance(digests, dict)
        or digests.keys() != needed
        or not words(*digests.values())
    ):
        raise KeyFault(f"{name}: the design file needs a digest of {sorted(needed)}")


def _within(name: str, bounds: Mapping, runs: Iterable[tuple[str, Mapping]]) -> None:
    """The truth has to respect the largest possible values itself."""
    for event, targets in runs:
        if found := ranges.beyond(targets, bounds):
            k = next(iter(found))
            raise KeyFault(f"{name}: {event} exceeds the upper bound of {k}")


def _question(record: Mapping, key: Key, fitting: Fitting, scale: float) -> Question:
    """Rebuild one claim from the answers alone and compare its reference statuses."""
    claim = consequences.from_json(record)
    known = {a.event: a for a in key.answers.values()}
    event, control = known[claim.event], known[claim.control]
    if event.role == "control" or control.role != "control":
        raise ValueError("a claim compares a forecast or challenge with a control")
    time = np.asarray(event.schedule["time"], float)
    if any(event.schedule[k] != control.schedule[k] for k in ("time", "initial")):
        raise ValueError("the event and its control differ in their clock or start")
    inputs = [
        np.array([a.schedule["inputs"][k] for k in sorted(a.schedule["inputs"])], float)
        for a in (event, control)
    ]
    ranges = tuple(differing(*inputs))
    if not ranges:
        raise ValueError("the event and its control have the same inputs")
    sd, yardstick = fitting.scales[claim.output], np.asarray(record["yardstick"], float)
    if not sd > 0:
        raise ValueError("the output does not vary in the fitting events")
    if yardstick.shape != time.shape or not np.all(np.isfinite(yardstick)):
        raise ValueError("the yardstick is not a complete curve")
    curves = (a.targets[claim.output] for a in (event, control))
    reference = scoring.Trace(time, *curves, ranges, sd)
    rows = scoring.describe(claim, reference, yardstick, scale)
    statuses = {r["component"]: r["reference_status"] for r in rows}
    if statuses != record["reference_status"]:
        raise ValueError("its references changed their status since they were locked")
    return Question(claim, reference, yardstick)


def _case(root: Path, name: str, entry: Mapping) -> Case:
    request, answers, claims = (
        _sealed(
            root / kind / f"{name}.json",
            f"{name}: the {kind} file",
            entry["sha256"][kind],
        )
        for kind in SEALED
    )
    packet, clean = _packet(root, name), _packet(root, entry["clean_packet"])
    key = verify(
        request,
        packet.task,
        answers,
        packet=name,
        phase=entry["phase"],
        roles=entry["roles"],
    )
    primary = tuple(entry["primary"])
    if not set(primary) <= set(key.contract.domains):
        raise KeyFault(f"{name}: the shared outputs are not its targets")
    rows = clean_rows(packet, clean)
    if faults := training_faults(rows, key.contract.domains):
        raise KeyFault(f"{name}: its clean training event {faults[0]}")
    fitting, questions = Fitting.from_rows(rows), []
    one_system(key, rows, fitting.scales)
    bounds = entry["upper_bounds"]
    if set(bounds) - set(key.contract.domains):
        raise KeyFault(f"{name}: an upper bound belongs to no target")
    runs = [(f"event {a.event}", a.targets) for a in key.answers.values()]
    runs += [(f"training event {r['trajectory_id']}", r["targets"]) for r in rows]
    _within(name, bounds, runs)
    if claims.keys() != {"packet", "time_scale", "claims"}:
        raise KeyFault(f"{name}: a claims file holds a packet, a time scale and claims")
    scale = claims["time_scale"]
    if claims["packet"] != name or not (isinstance(scale, float) and scale > 0):
        raise KeyFault(f"{name}: the claims file needs its packet and a time scale")
    if not isinstance(claims["claims"], list):
        raise KeyFault(f"{name}: the claims file needs a list of claims")
    for i, record in enumerate(claims["claims"]):
        try:
            questions.append(_question(record, key, fitting, scale))
        except FAULTS as error:
            raise KeyFault(f"{name}: claim {i + 1} is faulty: {error}") from error
    if len({q.claim.key for q in questions}) != len(questions):
        raise KeyFault(f"{name}: a claim is listed twice")
    return Case(
        name,
        entry["system"],
        entry["family"],
        primary,
        key,
        fitting,
        tuple(questions),
        scale,
        dict(bounds),
    )


def load(
    root: Path, expected: str | None = None, same_code: bool = True
) -> tuple[list[Case], str]:
    """Every packet of a study, checked, with the digest of its design file.

    ``expected`` is the digest that the custodian published before any forecast. With
    ``same_code`` the study has to come from the code and the environment that read it.
    """
    try:
        design = read_json(root / "design.json")
    except FAULTS as error:
        raise KeyFault(f"unreadable design file: {error}") from error
    if not isinstance(design, dict) or not design:
        raise KeyFault("the design file lists no packet")
    digest = content_sha256(design)
    if expected is not None and digest != expected:
        raise KeyFault("the design file differs from its published digest")
    for name, entry in design.items():
        _entry(name, entry)
    if len({v["system"] for v in design.values()}) != len(design):
        raise KeyFault("a study holds one packet per system")
    if len({v["phase"] for v in design.values()}) != 1:
        raise KeyFault("a study holds one phase")
    _protocol(root, design, same_code)
    listed = set(design) | {v["clean_packet"] for v in design.values()}
    for kind, needed in (("packets", listed), *((k, set(design)) for k in SEALED)):
        folder = root / kind
        found = {p.name.removesuffix(".json") for p in folder.glob("[!.]*")}
        if found != needed:
            odd = ", ".join(sorted(found ^ needed))
            raise KeyFault(f"{kind}/ does not hold exactly the listed packets: {odd}")
    cases = []
    for name in sorted(design):
        try:
            cases.append(_case(root, name, design[name]))
        except KeyFault:
            raise
        except FAULTS as error:  # no check foresaw it, but it is still our mistake
            raise KeyFault(f"{name}: malformed file: {error!r}") from error
    return cases, digest
