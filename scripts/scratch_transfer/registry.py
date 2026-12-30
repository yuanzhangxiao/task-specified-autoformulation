"""Pin verified public packets, frozen engines and the complete sketch roster."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.discovery_llm import questions
from scripts.formal_evaluation import identity as ids
from scripts.function_comparison import batch
from scripts.function_revision import runner
from scripts.model_discovery import inputs

PLAN = ids.PROJECT / "docs/PHASE_C_SCRATCH_TRANSFER_PLAN.md"
PIN = "a8d7cc33d658a60f0f51c40cd111ab48fb33e19d872b0ad1461acae244cacab0"
FROZEN = "a5be392b7091e5085a3edffb306f7fe86df84d59"
SUCCESSOR = "7da3955a4667d609b41c897ac7d702586c639d24"
MODEL = "gpt-oss-120b"
REPS = (0, 1, 2)
ARMS = (
    "algorithm",
    "algorithm_library",
    *tuple(
        f"{arm}.s{rep}" for arm in ("frozen", "library", "successor") for rep in REPS
    ),
)
HEX = re.compile("[a-f0-9]{64}")


def original_sources() -> dict:
    """Check existing code against both Git snapshots, ignoring new packages."""
    if ids.sha(PLAN) != PIN:
        raise ValueError("Changed study registration")
    for pin, allowed in (
        (
            FROZEN,
            {
                "scripts/model_discovery/cli.py",
                "scripts/model_discovery/measurement_review.py",
            },
        ),
        (SUCCESSOR, set()),
    ):
        changes = subprocess.check_output(
            [
                "git",
                "-C",
                str(ids.PROJECT),
                "diff",
                "--name-only",
                "--no-renames",
                "--diff-filter=DMT",
                pin,
                "--",
                "scripts",
                "src",
                "configs",
                "pyproject.toml",
            ],
            text=True,
        ).splitlines()
        if set(changes) - allowed:
            raise ValueError("Frozen engine source differs from registration")
    return {
        "frozen": FROZEN,
        "successor": SUCCESSOR,
        "registration": PIN,
        "engine": p.digest(runner.sources()),
        "settings": p.SETTINGS_SHA,
        "registry": ids.sha(Path(__file__)),
        "client": ids.sha(Path(batch.__file__)),
    }


def public_paths(base: Path, item: dict) -> tuple[Path, Path]:
    """Resolve only the named public directories. Held files need not exist."""
    case = item["id"]
    if not isinstance(case, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", case):
        raise ValueError("Invalid public label")
    parent = Path("public", case)
    packet = parent / Path(item["packet"]).name
    request = parent / "request.json"
    if (
        not re.fullmatch(r"packet_[a-f0-9]{16}", packet.name)
        or item["packet"] != packet.as_posix()
        or item["request"] != request.as_posix()
        or item["schedules"] != f"held/{case}/schedules.json"
        or (base / "public").is_symlink()
        or (base / parent).is_symlink()
        or (base / parent).resolve() != base.resolve() / parent
    ):
        raise ValueError("Unexpected public packet paths")
    return base / packet, base / request


def compact_hash(files: dict) -> str:
    wire = json.dumps(files, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(wire.encode()).hexdigest()


def packet_identity(base: Path, item: dict) -> dict:
    """Reject a linked, changed, or pre-seeded task before any fitting work."""
    packet, request = public_paths(base, item)
    actual = inputs.fingerprint(packet, request)
    checks = item["sha256"]
    ids.exact(checks, {"packet", "request", "schedules"})
    if (
        actual["training"] != item["files"]
        or checks["packet"] != compact_hash(actual["training"])
        or actual["request"] != checks["request"]
        or not HEX.fullmatch(checks["schedules"])
    ):
        raise ValueError("Packet differs from the custodian's commitments")
    if p.read(request)["sketches"] != []:
        raise ValueError("Every system must start without sketches")
    return actual


def cases(base: Path, digest: str) -> dict[str, dict]:
    file = base / "manifest.json"
    if ids.sha(file) != digest:
        raise ValueError("Unexpected external panel digest")
    meta = p.read(file)
    if type(meta["version"]) is not int or meta["version"] != 1 or not meta["cases"]:
        raise ValueError("Invalid panel")
    records = {}
    for item in meta["cases"]:
        public_paths(base, item)
        if item["id"] in records:
            raise ValueError("Duplicate system")
        records[item["id"]] = {
            key: item[key]
            for key in ("id", "packet", "request", "schedules", "sha256", "files")
        }
    return dict(sorted(records.items()))


def bundle(folder: Path, origin: str, plans: dict[str, str]) -> str:
    """Pool identical request envelopes once. Sort by hash, never by a task feature."""
    return batch.seal(folder, origin, {tag: tag for tag in sorted(set(plans.values()))})


def register(base: Path, root: Path, digest: str) -> dict:
    """Only question text, roles and sampling settings can enter an initial draw."""
    methods = original_sources()
    public = cases(base, digest)
    records = {}
    jobs = {}
    folder = root / "transfers/initial"
    for case, item in public.items():
        records[case] = packet_identity(base, item)
        packet, request = public_paths(base, item)
        problem = inputs.load(packet, request)
        if problem.identity != records[case] or problem.records:
            raise ValueError("Unexpected initial content")
        brief = questions.public(packet)
        for rep in REPS:
            key = f"{case}/s{rep}"
            jobs[key] = batch.put(
                folder, questions.invitation(brief, p.profile(MODEL, rep))
            )
    data = {
        "methods": methods,
        "manifest": digest,
        "cases": records,
        "plans": jobs,
        "arms": list(ARMS),
    }
    tag = p.save(root / "enroll.json", data)
    first = bundle(folder, tag, jobs)
    return {
        "enrollment": tag,
        "initial": first,
        "cases": len(records),
        "distinct_plans": len(set(jobs.values())),
        "requests": 4 * len(set(jobs.values())),
    }


def enrolled(base: Path, root: Path, pin: str) -> tuple[dict, dict]:
    """Check all public commitments but do not touch embargoed schedules."""
    entry = p.load(root / "enroll.json", pin)
    data = cases(base, entry["manifest"])
    if (
        entry["methods"] != original_sources()
        or entry["arms"] != list(ARMS)
        or {c: packet_identity(base, item) for c, item in data.items()}
        != entry["cases"]
        or set(entry["plans"]) != {f"{c}/s{r}" for c in data for r in REPS}
    ):
        raise ValueError("Study inputs changed")
    return entry, data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("panel", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest")
    args = parser.parse_args()
    print(json.dumps(register(args.panel, args.root, args.manifest), sort_keys=True))


if __name__ == "__main__":
    main()
