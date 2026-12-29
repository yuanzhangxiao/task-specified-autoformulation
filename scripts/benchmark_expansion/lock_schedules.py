"""Draw the schedules of the final test from the announced round, and lock them.

The development schedules are public. The final test therefore gets fresh ones, and
nobody may know or choose them. Their key comes from a public random number whose round
was announced together with all finished models (see :mod:`announce`). Once the round is
out:

    python -m scripts.benchmark_expansion.lock_schedules \
        --announcement announcement.json \
        --private "$HOME/final-test/draw" --commitment commitment.json

The command asks two relays for the value, draws the schedules, and writes a public file
with the value, the digests of the schedules and the code. Everybody who repeats it gets
the same test. The folder called private holds nothing that a third person could not
compute by then. It is still kept away from the programs that forecast. A value can also
come from a file. Then its signature is checked, which needs the package ``py_ecc``.

A drawn panel is never replaced because its references look weak. The status of every
reference is written for the later report. The command can be repeated, also after an
interruption: it changes nothing.

The code has to be the announced one. If a mistake in it has to be corrected after the
announcement, ``--correction`` says what was changed and why, and ``--score-known`` says
whether anybody had seen a score by then. Both go into the public file and into the
result, with every file that has changed. The events stay the same: the code of the
announced commit draws them as well, in a copy of its own, and code that draws other
events is refused.

Only a rehearsal draws a key of its own, which nobody keeps.
"""

from __future__ import annotations

import argparse
import json
import secrets
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

from autoformalism.benchmarks.expansion import beacon, consequences, holdout, scoring
from autoformalism.benchmarks.expansion.events import Event, training
from autoformalism.benchmarks.expansion.release import publish
from autoformalism.benchmarks.expansion.simple_controls import forecast
from autoformalism.benchmarks.expansion.simulate import integrate
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS, System
from autoformalism.fitting.public_fitting import content_sha256
from scripts.benchmark_expansion import announce, provenance
from scripts.benchmark_expansion.study import FINAL, REHEARSAL

ORIGIN = {"announcement_sha256", "value"}
COMMITMENT = {
    "protocol",
    "purpose",
    "schedule_sha256",
    "drawn_from",
    "correction",
    "source",
}


def in_repository(path: Path) -> bool:
    """Is any existing parent folder a Git work tree?"""
    path = path.expanduser().resolve()
    return any((p / ".git").exists() for p in (path, *path.parents))


def _private(path: Path, value: dict) -> dict:
    """Write a private file once and return it as read back."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not path.exists():
        temporary = path.with_name(path.name + ".tmp")
        temporary.unlink(missing_ok=True)
        temporary.touch(mode=0o600)
        temporary.write_text(json.dumps(value, indent=1, sort_keys=True))
        temporary.replace(path)
    found = json.loads(path.read_text())
    if found != json.loads(json.dumps(value)):
        raise ValueError(f"{path} already holds something else")
    return found


def scheduled(system: System, key: str) -> tuple[list[Event], dict]:
    """The events of one system that belong to a key, and the content of their file."""
    rows = holdout.draw(system, key)
    nonce = sha256(f"nonce|{system.key}|{key}".encode()).hexdigest()
    return rows, holdout.record(system, rows, nonce)


def schedule_digests(key: str, systems: Mapping[str, System] = SYSTEMS) -> dict:
    """The digest of every schedule that belongs to a key. Every computer agrees."""
    return {k: content_sha256(scheduled(s, key)[1]) for k, s in systems.items()}


def announced_digests(announced: Mapping, key: str) -> dict:
    """What the code of the announced commit draws for a key."""
    question = (
        "import json, sys\n"
        "from scripts.benchmark_expansion.lock_schedules import schedule_digests\n"
        "print(json.dumps(schedule_digests(sys.argv[1])))"
    )
    return provenance.ask(announced["source"]["commit"], question, key)


def reference_statuses(system: System, rows: list[Event]) -> dict:
    """Which components each drawn panel can support, under both laws."""
    out = {}
    lookup = {e.event_id: e for e in rows}
    for law in LAWS:
        train = integrate(system, law, training(system))
        held = integrate(system, law, rows)
        if not system.valid(held.states).all():
            raise RuntimeError(f"{system.key}: a drawn event leaves the domain")
        for claim in consequences.claims(system):
            sd = float(train.outputs[claim.output].std())
            ref = consequences.reference(system, claim, held, rows, sd)
            simple = forecast(
                system, claim, lookup[claim.event], train, training(system)
            )[claim.event]["targets"][claim.output]
            for r in scoring.describe(claim, ref, simple, system.scale):
                key = f"{law}/{claim.key}/{r['component']}"
                out[key] = r["reference_status"]
    return out


def read_commitment(path: Path) -> dict:
    """The published file of a lock."""
    found = json.loads(path.read_text())
    if not isinstance(found, dict) or found.keys() != COMMITMENT:
        raise ValueError(f"{path} is no commitment: it holds {sorted(COMMITMENT)}")
    origin, final = found["drawn_from"], found["purpose"] == FINAL
    if final and (not isinstance(origin, dict) or origin.keys() != ORIGIN):
        raise ValueError(f"{path} does not say from which value it was drawn")
    return found


def statuses_file(private: Path, source: Mapping) -> Path:
    """Where the statuses are that a certain version of the code gives."""
    version = content_sha256([source["files"], source["environment"]])[:12]
    return private / "reference_statuses" / f"{version}.json"


def drawing(announced: Mapping, value: Mapping) -> dict:
    """The key of the final test and where it comes from."""
    value = beacon.check(value, announced["beacon"]["round"])
    origin = {"announcement_sha256": content_sha256(announced), "value": value}
    return {"key": beacon.key(value), "purpose": FINAL, "drawn_from": origin}


def _throwaway() -> dict:
    """A key for a rehearsal."""
    return {"key": secrets.token_hex(32), "purpose": REHEARSAL, "drawn_from": None}


def lock(
    private: Path,
    commitment: Path,
    systems: Mapping[str, System] | None = None,
    drawn: Mapping | None = None,
    correction: Mapping | None = None,
) -> dict:
    """Lock the schedules of one key once and return their public commitment.

    ``drawn`` is the :func:`drawing` of the final test. Without it this is a rehearsal
    with a key that nobody has seen. The key comes first and everything follows from it.
    A repeat, also after an interruption, therefore continues with the same key and
    never draws another test. The key and the commitment name their purpose, so that
    the schedules of a rehearsal can never serve the final test.
    """
    systems = SYSTEMS if systems is None else systems
    path, source = private / "key.json", provenance.identity()
    if in_repository(private):
        raise ValueError("keep the private folder outside every Git repository")
    purpose = REHEARSAL if drawn is None else FINAL
    if path.exists():
        known = json.loads(path.read_text())
        if known.get("purpose") != purpose:
            raise ValueError(f"{private} belongs to a {known.get('purpose')}")
        if drawn is not None and known != dict(drawn):
            raise ValueError(f"{private} belongs to another round or announcement")
    else:
        if any(p.suffix != ".tmp" for p in private.glob("[!.]*")):
            raise ValueError("the private folder must be new")
        if commitment.exists():
            raise ValueError("a commitment was already published at this path")
        private.mkdir(parents=True, exist_ok=True)
        private.chmod(0o700)
        known = _private(path, _throwaway() if drawn is None else dict(drawn))
    key = known["key"]
    digests, statuses = {}, {}
    for name, system in systems.items():
        rows, content = scheduled(system, key)
        data = _private(private / "schedules" / f"{name}.json", content)
        digests[name] = content_sha256(data)
        found = holdout.load(
            system, private / "schedules" / f"{name}.json", digests[name]
        )
        if found != rows:
            raise RuntimeError(f"{name}: the locked schedule did not round trip")
        statuses[name] = reference_statuses(system, rows)
    _private(statuses_file(private, source), statuses)
    public = {
        "protocol": holdout.PROTOCOL,
        "purpose": purpose,
        "schedule_sha256": digests,
        "drawn_from": known["drawn_from"],
        "correction": None if correction is None else dict(correction),
        "source": source,
    }
    publish(commitment, json.dumps(public, indent=2, sort_keys=True) + "\n")
    return public


def corrected(
    announced: Mapping, reason: str = "", score_known: bool | None = None
) -> dict | None:
    """What changed since the announcement. A change needs a reason and an honest date.

    ``docs`` is the only folder that a later commit may change without this.
    """
    files = provenance.changed_files(announced["source"]["commit"])
    computer = provenance.environment_changes(announced["source"])
    if not files and not computer:
        if reason.strip():
            raise ValueError("the code is the announced one, so there is no correction")
        return None
    if not reason.strip() or score_known is None:
        what, (first, *others) = "code" if files else "computer", files + computer
        more = f" and {len(others)} more" if others else ""
        raise ValueError(
            f"the {what} is not the announced one ({first}{more}). Use the announced "
            "commit and versions, or say with --correction what had to be changed and "
            "why, and with --score-known whether anybody knew a score by then"
        )
    return {
        "reason": reason.strip(),
        "a_score_was_known": score_known,
        "changed_files": files,
        "changed_environment": computer,
    }


def announced_value(announced: Mapping, path: Path | None = None) -> dict:
    """The value of the announced round from two relays, or from a file if signed."""
    number = announced["beacon"]["round"]
    if path is None:
        return beacon.fetch(number)
    value = beacon.check(json.loads(path.read_text()), number)
    if not beacon.signed(value):
        raise ValueError(f"the signature of round {number} is not valid")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--announcement", required=True, type=Path)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--commitment", required=True, type=Path)
    parser.add_argument("--correction", default="", help="what was changed, and why")
    parser.add_argument("--score-known", choices=("yes", "no"), help="by then")
    parser.add_argument(
        "--value", type=Path, help="a file with the round, instead of asking the relays"
    )
    args = parser.parse_args()
    try:
        if why := provenance.unfit(provenance.record()):
            raise ValueError(why)
        announced = announce.read(args.announcement)
        known = None if args.score_known is None else args.score_known == "yes"
        correction = corrected(announced, args.correction, known)
        value = announced_value(announced, args.value)
        drawn = drawing(announced, value)
        if schedule_digests(drawn["key"]) != announced_digests(announced, drawn["key"]):
            raise ValueError(
                "this code draws other events than the announced one, which no "
                "correction can do; it needs a new announcement"
            )
        places = args.private.expanduser(), args.commitment.expanduser()
        public = lock(*places, drawn=drawn, correction=correction)
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"nothing was locked: {error}") from None
    print(f"round {value['round']}: {value['randomness']}")
    print(f"locked {len(public['schedule_sha256'])} schedules; {args.commitment}")
    for kind in ("changed_files", "changed_environment") if correction else ():
        for what in correction[kind]:
            print(f"not as announced: {what}")


if __name__ == "__main__":
    main()
