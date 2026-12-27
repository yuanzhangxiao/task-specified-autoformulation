"""Which code and which environment locked, built or scored a study.

A digest of the study files does not say what produced them, and a changed scorer can
change a score without touching them. The record made here is published when schedules
are locked and compared again when the study is built and when it is scored:

* ``commit`` and ``clean``: the Git revision, and whether the checkout holds exactly it.
* ``trees``: Git's own digests of the folders with code and configurations at that
  commit. They cover every file of the project that Python can load. A later commit that
  only adds a document or a published digest leaves them as they are.
* ``files``: digests of the files that decide a schedule, a packet, a truth or a score:
  the generator, the scripts of the custodian and of the scorer, the registered
  configurations, and the shared helpers that they use for seals, slots, noise and the
  request format. They name what has changed.
* ``environment``: Python, the numerical packages and the kind of machine.

The record is honest only if the code that runs is the code of this checkout. Every
loaded module of the project therefore has to be exactly the file that belongs to its
name. A second copy inside the checkout, such as a scratch folder that Git ignores or an
old installation in the virtual environment, is refused like one beside it.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from collections.abc import Mapping
from copy import deepcopy
from functools import cache
from hashlib import sha256
from importlib import metadata
from pathlib import Path

from autoformalism.benchmarks.expansion.release import file_sha256

ROOT = Path(__file__).resolve().parents[2]
TREES = ("configs", "scripts", "src")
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
    "src/autoformalism/research/integrated_forecast.py",
    "src/autoformalism/schemas/public_fitting.py",
    "src/autoformalism/staged_topology.py",
)
PACKAGES = ("numpy", "scipy", "pydantic")
RECORD = {"commit", "clean", "trees", "files", "environment"}


# ------------------------------------------------------------------- what is on disk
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


def _git(root: Path, *words: str) -> list[str]:
    done = subprocess.run(
        ["git", "-C", str(root), *words], capture_output=True, text=True, check=True
    )
    return done.stdout.splitlines()


def changes(root: Path = ROOT) -> list[str]:
    """Files that differ from the commit, and files that Git was told not to look at.

    Untracked files count, because Python could import them. Ignored files do not.
    """
    found = [
        line[3:]
        for line in _git(root, "status", "--porcelain", "--untracked-files=normal")
    ]
    hidden = [
        line[2:]
        for line in _git(root, "ls-files", "-v")
        if line[0].islower() or line[0] == "S"
    ]
    return found + hidden


def revision(root: Path = ROOT) -> dict:
    """The commit, its folders with code, and whether the checkout is exactly it.

    Without Git, or for a copy inside another repository, nothing is known.
    """
    try:
        (top,) = _git(root, "rev-parse", "--show-toplevel")
        if not Path(top).samefile(root):
            raise ValueError("a copy inside another repository")
        (commit,) = _git(root, "rev-parse", "HEAD")
        listed = [line.split(maxsplit=3) for line in _git(root, "ls-tree", "HEAD")]
        clean = not changes(root)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return {"commit": None, "clean": None, "trees": {}}
    trees = {name: digest for _, _, digest, name in listed if name in TREES}
    top_level = [f"{d} {n}" for _, _, d, n in listed if n.endswith(".py")]
    trees["*.py"] = sha256("\n".join(top_level).encode()).hexdigest()
    return {"commit": commit, "clean": clean, "trees": trees}


# ------------------------------------------------------------------- what is running
@cache
def _at_home(name: str, file: str) -> bool:
    """Is a module the file of this checkout that belongs to its name?

    The comparison is made by the disk, so upper and lower case do not matter.
    """
    top = ROOT / "src" if name.split(".")[0] == "autoformalism" else ROOT
    place, found = top.joinpath(*name.split(".")), Path(file)
    known = (place.with_name(f"{place.name}.py"), place / "__init__.py")
    return found.exists() and any(p.exists() and p.samefile(found) for p in known)


def foreign() -> str:
    """A loaded module of the project that comes from another place, or nothing.

    ``scripts`` has no __init__ file, so Python merges all folders of that name on its
    path, the current folder first. The virtual environment can also hold the package of
    another checkout.
    """
    for name, module in sorted(sys.modules.items()):
        spec = getattr(module, "__spec__", None)
        true_name = spec.name if name == "__main__" and spec else name
        file = getattr(module, "__file__", None)
        ours = true_name.split(".")[0] in ("autoformalism", "scripts")
        if ours and file and not _at_home(true_name, file):
            return f"{true_name} is loaded from {file}"
    return ""


@cache
def _record() -> dict:
    return {**revision(), "files": files(), "environment": environment()}


def record() -> dict:
    """The code and environment of this process. Refuses a mixture of two checkouts.

    The files are read once, because a process keeps the code that it has loaded.
    """
    if found := foreign():
        raise ValueError(
            f"{found}, not from {ROOT}. Go to the agreed checkout and set PYTHONPATH "
            "again, as the guide says"
        )
    return deepcopy(_record())


# ------------------------------------------------------------------------ comparison
def differences(before: object, now: Mapping | None = None) -> list[str]:
    """What has changed since a record was made, in words. Empty if nothing has.

    The commit itself may differ, as long as no folder with code has changed.
    """
    now = record() if now is None else now
    incomplete = ["the earlier record of the code is not complete"]
    if not isinstance(before, Mapping) or before.keys() != now.keys():
        return incomplete
    parts = ("files", "environment", "trees")
    if any(not isinstance(before[p], Mapping) for p in parts):
        return incomplete
    out = []
    for part in parts:
        a, b = before[part], now[part]
        changed = [k for k in sorted({*a, *b}) if a.get(k) != b.get(k)]
        out += {
            "files": [f"{k} has changed" for k in changed],
            "environment": [
                f"{k} was {a.get(k, 'absent')} and is {b.get(k, 'absent')}"
                for k in changed
            ],
            "trees": [
                f"{k} at commit {now['commit']} is not {k} at commit {before['commit']}"
                for k in changed
            ],
        }[part]
    return out


def unfit(state: Mapping) -> str:
    """Why this checkout cannot be used for a formal step, or nothing."""
    if state["commit"] is None:
        return "this folder is no Git checkout; use one of the agreed commit"
    if not state["clean"]:
        found = changes()
        more = f" and {len(found) - 1} more" if len(found) > 1 else ""
        named = f" ({found[0]}{more})" if found else ""
        return f"the checkout differs from its commit{named}; use a fresh one"
    return ""
