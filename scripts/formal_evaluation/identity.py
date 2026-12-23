"""Immutable method identities. Keep the Git dependency at freeze time only."""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

from autoformalism.fitting.public_fitting import _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import operators, trial
from scripts.graph_release.release import read_json
from scripts.protected_rehearsal import policy
from scripts.shape_arguments import policies, screen

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
RULES = PROJECT / "configs/phase_c_formal_evaluation_v1.json"
FORMAT = "formal-open-loop-1"
DIGEST = "artifact_sha256"


def sha(path: Path) -> str:
    """Raw file digest for archives and executable source."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file at {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def exact(record: dict, fields: set[str]) -> None:
    """Reject ambiguous or extended envelopes, including unexpected truth fields."""
    if not isinstance(record, dict) or record.keys() != fields:
        raise ValueError(f"Expected exactly {sorted(fields)}")


def check(record: dict, expected: str) -> dict:
    """A self-reported digest alone cannot authorize a replacement."""
    if (
        not isinstance(record, dict)
        or record.get(DIGEST) != expected
        or content_hash({k: v for k, v in record.items() if k != DIGEST}) != expected
    ):
        raise ValueError("Record differs from external commitment")
    return record


def read(path: Path, expected: str) -> dict:
    if path.is_symlink():
        raise ValueError("Refuse linked evaluation file")
    return check(read_json(path), expected)


def write(path: Path, payload: dict) -> dict:
    """Immutable JSON including strict verification on resume."""
    if DIGEST in payload or path.is_symlink():
        raise ValueError("Invalid destination or duplicate seal")
    if not path.exists():
        sealed_write(path, payload)
    return read(path, content_hash(payload))


def rules() -> dict:
    value = read_json(RULES)
    main = value["primary"]
    if (
        value["protocol"] != FORMAT
        or not re.fullmatch("[0-9a-f]{40}", value["construction_commit"])
        or main["max_evaluations_per_revision_slot"] != trial.LIMIT
        or main["simplicity_band"] != {"absolute": policy.ABS, "relative": policy.REL}
    ):
        raise ValueError("Registration differs from executable policy")
    return value


def engine_files(revision: str) -> list[str]:
    """Keep the exact set of older sources even when new research is added."""
    paths = [
        "src/autoformalism",
        "scripts",
        "pyproject.toml",
        "docs/PHASE_C_FORMAL_COORDINATES.md",
        "docs/PHASE_C_PROTECTED_REHEARSAL_PLAN.md",
        "docs/PHASE_C_JOINT_RESPONSE_PLAN.md",
    ]
    git = ["git", "-C", str(PROJECT)]
    # Ignore newly added files such as this evaluation interface. A changed,
    # deleted or renamed original is a change to the method.
    subprocess.run(
        [
            *git,
            "diff",
            "--quiet",
            "--no-renames",
            "--diff-filter=DMT",
            revision,
            "--",
            *paths,
        ],
        check=True,
    )
    names = subprocess.check_output(
        [*git, "ls-tree", "-r", "--name-only", "-z", revision, "--", *paths],
        text=True,
    ).split("\0")
    return sorted(p for p in names if p in paths or p.endswith(".py"))


def runtime(files: list[str]) -> dict:
    """Verify source, scorer, numerical libraries and searched operations."""
    if any(
        Path(p).is_absolute()
        or ".." in Path(p).parts
        or Path(p).parts[0] not in ("scripts", "src", "docs", "pyproject.toml")
        for p in files
    ):
        raise ValueError("Invalid source tree")
    return {
        "source": _source_identity(),
        "engine_files": content_hash({p: sha(PROJECT / p) for p in files}),
        "packages": _runtime(),
        "evaluator": {p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
        "rules": sha(RULES),
        "operations": list(policies.LIBRARY),
        "argument_templates": list(screen.TEMPLATES),
        "unary": sorted(operators._DIRECT),
        "binary": sorted(operators._BINARY),
    }
