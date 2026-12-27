"""Draw and lock fresh held-out schedules before a prospective comparison.

The development schedules are public. Before methods are compared, the custodian
runs this once, keeps the private folder away from every learner and from the
repository, and publishes only the commitment file. Nothing private is printed.

    python -m scripts.benchmark_expansion.lock_schedules \
        --private "$HOME/custodian/expansion-1" --commitment commitment.json

A drawn panel is never replaced because its references look weak. The status of
every reference is written to the private folder for the later report.
"""

from __future__ import annotations

import argparse
import json
import secrets
from collections.abc import Mapping
from pathlib import Path

from autoformalism.benchmarks.expansion import consequences, holdout, scoring
from autoformalism.benchmarks.expansion.events import Event, training
from autoformalism.benchmarks.expansion.release import source_identity
from autoformalism.benchmarks.expansion.simple_controls import forecast
from autoformalism.benchmarks.expansion.simulate import integrate
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS, System
from autoformalism.fitting.public_fitting import content_sha256


def in_repository(path: Path) -> bool:
    """Is any existing parent folder a Git work tree?"""
    path = path.expanduser().resolve()
    return any((p / ".git").exists() for p in (path, *path.parents))


def _private(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.touch(mode=0o600, exist_ok=False)
    path.write_text(json.dumps(value, indent=1, sort_keys=True))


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


def lock(
    private: Path, commitment: Path, systems: Mapping[str, System] | None = None
) -> dict:
    """Write private schedules once and return their public commitment."""
    systems = SYSTEMS if systems is None else systems
    if in_repository(private):
        raise ValueError("keep the private folder outside every Git repository")
    if private.exists() and any(private.iterdir()):
        raise ValueError("the private folder must be new")
    if commitment.exists():
        raise ValueError("a commitment was already published at this path")
    private.mkdir(parents=True, exist_ok=True)
    private.chmod(0o700)
    key, digests, statuses = secrets.token_hex(32), {}, {}
    for name, system in systems.items():
        rows = holdout.draw(system, key)
        data = holdout.record(system, rows, secrets.token_hex(32))
        path = private / "schedules" / f"{name}.json"
        _private(path, data)
        digests[name] = content_sha256(data)
        if holdout.load(system, path, digests[name]) != rows:
            raise RuntimeError(f"{name}: the locked schedule did not round trip")
        statuses[name] = reference_statuses(system, rows)
    _private(private / "key.json", {"key": key})
    _private(private / "reference_statuses.json", statuses)
    public = {
        "protocol": holdout.PROTOCOL,
        "schedule_sha256": digests,
        "generator_source_sha256": source_identity(),
    }
    commitment.parent.mkdir(parents=True, exist_ok=True)
    commitment.write_text(json.dumps(public, indent=2, sort_keys=True) + "\n")
    return public


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--commitment", required=True, type=Path)
    args = parser.parse_args()
    try:
        public = lock(args.private.expanduser(), args.commitment.expanduser())
    except ValueError as error:
        raise SystemExit(str(error)) from None
    print(f"locked {len(public['schedule_sha256'])} schedules; {args.commitment}")


if __name__ == "__main__":
    main()
