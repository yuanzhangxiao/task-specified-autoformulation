"""The folder of one study: write it once, and check that its files belong together.

    packets/<id>/                    learner files                        public
    requests/<id>.json               starts, clocks and commanded inputs  public
    submissions/<method>/<id>.json   what a method returns
    answers/<id>.json                the truth, private event names       custodian
    claims/<id>.json                 consequences and their yardsticks    custodian
    design.json                      roster, roles, sources and digests   custodian

``design.json`` binds the rest. For every packet it names the system, the outputs that
enter the error, the phase, the role of every private event, the packet with the clean
fitting events and the digests of the request, the answers and the claims. A packet is
named by the digest of its own content. The digest of the design file therefore covers
the whole study, and publishing it commits the custodian to all of it.

Nothing is scored unless everything agrees. :func:`load` stops with a ``KeyFault``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.benchmarks.expansion import consequences, release, scoring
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

SEALED = ("requests", "answers", "claims")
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
        "phase": answers["phase"],
        "clean_packet": clean_packet,
        "roles": dict(roles),
        "sha256": {kind: content_sha256(value) for kind, value in values.items()},
    }


def register(root: Path, design: Mapping[str, Mapping]) -> str:
    """Write the design file and return the digest that commits to the whole study."""
    publish(root / "design.json", json.dumps(design, indent=1) + "\n")
    return content_sha256(design)


# --------------------------------------------------------------------------- reading
def _json(path: Path) -> object:
    """Read a file whose objects name every field once."""
    return json.loads(path.read_text(), object_pairs_hook=unique)


def _sealed(root: Path, kind: str, name: str, digest: str) -> dict:
    try:
        path = root / kind / f"{name}.json"
        _json(path)
        value = read_seal(path)
    except FAULTS as error:
        raise KeyFault(f"{name}: unreadable {kind} file: {error}") from error
    if content_sha256(value) != digest:
        raise KeyFault(f"{name}: the {kind} file is not the one in the design file")
    return value


def _packet(root: Path, name: str) -> release.Packet:
    """A learner packet whose training rows are complete and whose names are unique."""
    folder = root / "packets" / name
    try:
        for path in folder.glob("*.json"):
            _json(path)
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
    if not words(*(entry[k] for k in ("system", "family", "phase", "clean_packet"))):
        raise KeyFault(f"{name}: system, family, phase and clean packet need names")
    if not isinstance(primary, list) or not primary or not words(*primary):
        raise KeyFault(f"{name}: the shared outputs are not its targets")
    if len(set(primary)) != len(primary):
        raise KeyFault(f"{name}: a shared output is listed twice")
    if not isinstance(roles, dict) or not words(*roles, *roles.values()):
        raise KeyFault(f"{name}: every event needs a name and a role")
    if (
        not isinstance(digests, dict)
        or digests.keys() != set(SEALED)
        or not words(*digests.values())
    ):
        raise KeyFault(f"{name}: the design file needs a digest of {SEALED}")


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
        _sealed(root, kind, name, entry["sha256"][kind]) for kind in SEALED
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
    )


def load(root: Path, expected: str | None = None) -> tuple[list[Case], str]:
    """Every packet of a study, checked, with the digest of its design file.

    ``expected`` is the digest that the custodian published before any forecast.
    """
    try:
        design = _json(root / "design.json")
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
