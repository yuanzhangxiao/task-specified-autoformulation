"""Which code and which environment locked, built or scored a study.

A digest of the study files does not say what produced them, and a changed scorer can
change a score without touching them. The record made here is published when schedules
are locked and compared again when the study is built and when it is scored:

* ``commit``: the Git revision. It covers every file of the project. ``clean`` says that
  nothing in the checkout differs from it.
* ``files``: digests of the files that decide a schedule, a packet, a truth or a score:
  the generator, the scripts of the custodian and of the scorer, the registered
  configurations, and the shared helpers that they use for seals, slots, noise and the
  request format. They name what changed.
* ``environment``: Python, the numerical packages and the kind of machine.
"""

from __future__ import annotations

import platform
import subprocess
from collections.abc import Mapping
from copy import deepcopy
from functools import cache
from importlib import metadata
from pathlib import Path

import autoformalism
from autoformalism.benchmarks.expansion.release import file_sha256

ROOT = Path(__file__).resolve().parents[2]
SCOPE = (  # files and patterns, relative to the project
    "configs/phase_c_expansion_grouped_halves.json",
    "configs/phase_c_expansion_run_grid.csv",
    "scripts/benchmark_expansion/*.py",
    "scripts/benchmark_observations.py",
    "scripts/formal_evaluation/requests.py",
    "src/autoformalism/benchmarks/audited_release.py",
    "src/autoformalism/benchmarks/expansion/*.py",
    "src/autoformalism/fitting/public_fitting.py",
    "src/autoformalism/research/formal_task.py",
    "src/autoformalism/schemas/public_fitting.py",
    "src/autoformalism/staged_topology.py",
)
PACKAGES = ("numpy", "scipy", "pydantic")


def files(root: Path = ROOT) -> dict[str, str]:
    """Digest of every file in scope, by its path in the project."""
    out = {}
    for pattern in SCOPE:
        found = sorted(root.glob(pattern))
        if not found:
            raise FileNotFoundError(f"{pattern} is missing in {root}")
        out |= {p.relative_to(root).as_posix(): file_sha256(p) for p in found}
    return dict(sorted(out.items()))


def environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        **{k: metadata.version(k) for k in PACKAGES},
        "machine": f"{platform.system()} {platform.machine()}",
    }


def revision(root: Path = ROOT) -> dict[str, str | bool | None]:
    """The Git commit, and whether the checkout holds exactly that commit.

    Untracked files count as a difference, because Python could import them. Ignored
    files do not. Without Git both values are None.
    """

    def git(*words: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(root), *words], capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    try:
        top, commit = git("rev-parse", "--show-toplevel"), git("rev-parse", "HEAD")
        changes = git("status", "--porcelain", "--untracked-files=normal")
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "clean": None}
    if Path(top).resolve() != root:  # a copy inside another repository
        return {"commit": None, "clean": None}
    return {"commit": commit, "clean": not changes}


@cache
def _record() -> dict:
    package = Path(autoformalism.__file__).resolve()
    if ROOT / "src" not in package.parents:
        raise RuntimeError(
            f"the scripts come from {ROOT} and the package from {package.parent}; "
            "set PYTHONPATH to one checkout"
        )
    return {**revision(), "files": files(), "environment": environment()}


def record() -> dict:
    """The code and environment of this process. Refuses a mixture of two checkouts.

    It is read once, because a process keeps the code that it has loaded.
    """
    return deepcopy(_record())


def differences(before: object, now: Mapping | None = None) -> list[str]:
    """What has changed since a record was made, in words. Empty if nothing has."""
    now = record() if now is None else now
    if not isinstance(before, Mapping) or before.keys() != now.keys():
        return ["the earlier record of the code is not complete"]
    out = []
    if before["commit"] != now["commit"]:
        out.append(f"commit {before['commit']} is now {now['commit']}")
    for part in ("files", "environment"):
        a, b = before[part], now[part]
        if not isinstance(a, Mapping):
            return ["the earlier record of the code is not complete"]
        out += [
            f"{k}: {a.get(k, 'absent')} is now {b.get(k, 'absent')}"
            if part == "environment"
            else f"{k} has changed"
            for k in sorted({*a, *b})
            if a.get(k) != b.get(k)
        ]
    return out


def unfit(state: Mapping) -> str:
    """Why this checkout cannot be used for a formal step, or nothing."""
    if state["commit"] is None:
        return "use a Git checkout of the agreed commit"
    if not state["clean"]:
        return "the checkout differs from its commit; use a fresh one"
    return ""
