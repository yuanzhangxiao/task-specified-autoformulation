"""Draw and lock fresh held-out schedules before a prospective comparison.

The development schedules are public. Before methods are compared, the custodian
runs this once, keeps the private folder away from every learner and from the
repository, and publishes only the commitment file. Nothing private is printed.

    python -m scripts.benchmark_expansion.lock_schedules \
        --private "$HOME/custodian/expansion-1" --commitment commitment.json

A drawn panel is never replaced because its references look weak. The status of
every reference is written to the private folder for the later report. The command can
be repeated, also after an interruption: it keeps the first key and changes nothing.
With corrected code and a new commitment file it keeps the schedules as well. Only the
statuses are written anew, beside the old ones.

The commitment also names the commit, the files and the environment that drew the
schedules. The study has to be built and scored with the same ones, so the command wants
a clean checkout of the agreed commit.
"""

from __future__ import annotations

import argparse
import json
import secrets
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

from autoformalism.benchmarks.expansion import consequences, holdout, scoring
from autoformalism.benchmarks.expansion.events import Event, training
from autoformalism.benchmarks.expansion.release import publish
from autoformalism.benchmarks.expansion.simple_controls import forecast
from autoformalism.benchmarks.expansion.simulate import integrate
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS, System
from autoformalism.fitting.public_fitting import content_sha256
from scripts.benchmark_expansion import provenance
from scripts.benchmark_expansion.study import PRIVATE

COMMITMENT = {"protocol", "purpose", "schedule_sha256", "source"}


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
    return found


def statuses_file(private: Path, source: Mapping) -> Path:
    """Where the statuses are that a certain version of the code gives."""
    version = content_sha256([source["files"], source["environment"]])[:12]
    return private / "reference_statuses" / f"{version}.json"


def lock(
    private: Path,
    commitment: Path,
    systems: Mapping[str, System] | None = None,
    purpose: str = PRIVATE,
) -> dict:
    """Lock private schedules once and return their public commitment.

    The key is drawn first and everything follows from it. A repeat, also after an
    interruption, therefore continues with the same key and never draws another test.
    The key and the commitment name the ``purpose``, so that the schedules of a
    rehearsal can never serve a private test.
    """
    systems = SYSTEMS if systems is None else systems
    path, source = private / "key.json", provenance.record()
    if in_repository(private):
        raise ValueError("keep the private folder outside every Git repository")
    if path.exists():
        known = json.loads(path.read_text())
        if known.get("purpose") != purpose:
            raise ValueError(f"{private} belongs to a {known.get('purpose')}")
        key = known["key"]
    else:
        if any(p.suffix != ".tmp" for p in private.glob("[!.]*")):
            raise ValueError("the private folder must be new")
        if commitment.exists():
            raise ValueError("a commitment was already published at this path")
        private.mkdir(parents=True, exist_ok=True)
        private.chmod(0o700)
        drawn = {"key": secrets.token_hex(32), "purpose": purpose}
        key = _private(path, drawn)["key"]
    digests, statuses = {}, {}
    for name, system in systems.items():
        rows = holdout.draw(system, key)
        nonce = sha256(f"nonce|{name}|{key}".encode()).hexdigest()
        data = _private(
            private / "schedules" / f"{name}.json", holdout.record(system, rows, nonce)
        )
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
        "source": source,
    }
    if commitment.exists():  # a later commit without a change of code is a repeat
        before = read_commitment(commitment)["source"]
        if not provenance.differences(before, source):
            public["source"] = before
    publish(commitment, json.dumps(public, indent=2, sort_keys=True) + "\n")
    return public


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--commitment", required=True, type=Path)
    args = parser.parse_args()
    try:
        if why := provenance.unfit(provenance.record()):
            raise ValueError(f"nothing was locked: {why}")
        public = lock(args.private.expanduser(), args.commitment.expanduser())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    print(f"locked {len(public['schedule_sha256'])} schedules; {args.commitment}")
    print(f"compare with the agreed commit: {public['source']['commit']}")


if __name__ == "__main__":
    main()
