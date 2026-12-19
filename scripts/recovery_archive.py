"""Stage-specific training provenance for independent retries."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import matched_locks

COMMON = (
    "recovery_archive",
    "run_public_cstr_discovery",
    "protected_response",
    "matched_locks",
    "forecast_acceptance",
    "forecast_domain",
    "load_feedback_fit",
    "continue_guarded_response",
    "run_joint_rehearsal",
    "conditional_coefficients",
    "profile_recovery",
    "recovery_search",
    "recovery_admission",
)


def identity(source: Path, extra: tuple[str, ...]):
    """Pin a complete training inventory separately from downstream scoring."""
    return {
        "source": matched_locks.index(source)["artifact_sha256"],
        "runtime": _runtime(),
        "library": _source_identity(),
        "scripts": {
            k: content_hash(Path(__file__).with_name(k + ".py").read_text())
            for k in COMMON + extra
        },
    }


def register(root: Path, source: Path, policy: str):
    return sealed_write(
        root / "rescue.json",
        identity(source, ("recovery_branches", "recovery_polish", "recovery_response"))
        | {"policy": policy},
    )["artifact_sha256"]
