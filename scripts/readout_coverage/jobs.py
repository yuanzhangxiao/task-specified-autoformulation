"""Execute each original start once and bind its full numerical replay."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.locks import plain
from scripts.process_evidence import optimize, study
from scripts.stationary_control import fitting, review

from .design import option


@dataclass(frozen=True)
class Slot:
    folder: Path
    screen: str
    case: study.Case
    observed: dict
    form: dict
    start: int
    arm: str
    expected: str | None
    verify: bool

    @property
    def anchor(self) -> dict:
        return {
            "screen": self.screen,
            "key": self.case.key,
            "equation": self.form["key"],
            "arm": self.arm,
            "start": self.start,
        }


def bound(path: Path, anchor: dict, create, verify: bool) -> dict:
    """Reuse a write-once checkpoint only for the exact same assignment."""
    if path.is_symlink():
        raise ValueError("Linked checkpoint")
    if path.exists():
        record = sealed_read(path)
        if record["anchor"] != anchor:
            raise ValueError("Changed checkpoint assignment")
        return record
    if verify:
        raise ValueError("Missing checkpoint")
    return ids.write(path, {"anchor": anchor, "value": plain(create())})


def commit(path: Path, row: dict, verify: bool) -> dict:
    """Check a derived receipt without rerunning a missing prerequisite."""
    if verify:
        if not path.is_file():
            raise ValueError(f"Missing prerequisite {path.name}")
        return ids.read(path, ids.content_hash(plain(row)))
    return ids.write(path, plain(row))


def execute(job: Slot) -> dict:
    """The training functions receive only projected or original seeds and levels."""
    c = job.case
    design = option(job.form, job.start)
    fixed, status = review.restriction(c, job.observed, design)
    if job.arm not in ("free", "fixed") or status != job.form["restriction"]:
        raise ValueError("Changed arm or applicability")
    if job.arm == "fixed" and fixed is None:
        raise ValueError("Missing equilibrium")
    rule = fixed if job.arm == "fixed" else None

    def estimate():
        if rule is None:
            return optimize.attempt(c.brief, c.data, design, [])
        return fitting.attempt(c.brief, c.data, design, [], rule)

    directory = job.folder / "slots" / c.key / job.form["key"]
    name = f"{job.arm}-{job.start}"
    saved = bound(directory / f"{name}.json", job.anchor, estimate, job.verify)
    record = saved["value"]
    if record["option"] != design:
        raise ValueError("Changed native start")
    checked = review.assess(c, job.observed, name, record, [], rule)
    parity = ids.content_hash(record) == job.expected if job.expected else None
    evidence = commit(
        directory / f"{name}-audit.json",
        {
            "anchor": job.anchor,
            "fit": saved[ids.DIGEST],
            "assessment": checked,
            "original_hash": job.expected,
            "parity": parity,
        },
        job.verify,
    )
    return review.compact(checked) | {
        "start": job.start,
        "fit": saved[ids.DIGEST],
        "audit": evidence[ids.DIGEST],
        "parity": parity,
        "reference_hash": job.expected,
        "coefficients": record["result"].get("theta"),
        "mesh_max": record["result"].get("mesh_max"),
        "mesh_rms": record["result"].get("mesh_rms"),
    }
