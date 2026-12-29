"""Which code and which environment locked, built or scored a study.

A digest of the study files does not say what produced them, and a changed scorer can
change a score without touching them. The record made here is published when schedules
are locked and compared again when the study is built and when it is scored:

* ``commit`` and ``clean``: the Git revision, and whether the checkout holds exactly it.
* ``trees``: Git's own digests of everything at the top of the project except ``docs``.
  So a later commit may add a document or a published digest there, and nothing else.
* ``files``: digests of the files that decide a schedule, a packet, a truth or a score:
  the generator, the scripts of the custodian and of the scorer, the registered
  configurations, and the shared helpers that they use for seals, slots, noise and the
  request format. They name what has changed.
* ``environment``: Python, the numerical packages, the kind of machine, the library that
  multiplies matrices, and the last digits of a few fixed solutions.

:func:`identity` is the same without the commit. Only that goes into files that somebody
else has to be able to make again, because publishing a digest makes a new commit. The
announcement names the commit.

**Other computers give other last digits.** numpy alone has two official versions for a
Mac, with different matrix libraries. The true answers then agree to twelve digits and
more, but no digest of them does. ``environment`` says so, and :mod:`repeat` compares
numbers and not only digests.

The record is honest only if the code that runs is the code of this checkout. Every
loaded module of the project therefore has to be exactly the file that belongs to its
name. A second copy inside the checkout, such as a scratch folder that Git ignores or an
old installation in the virtual environment, is refused like one beside it.
"""

from __future__ import annotations

import io
import json
import os
import platform
import re
import subprocess
import sys
import tarfile
from collections.abc import Mapping
from copy import deepcopy
from functools import cache
from hashlib import sha256
from importlib import machinery, metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from autoformalism.benchmarks.expansion import holdout
from autoformalism.benchmarks.expansion.release import file_sha256
from autoformalism.benchmarks.expansion.simulate import integrate
from autoformalism.benchmarks.expansion.systems import SYSTEMS

ROOT = Path(__file__).resolve().parents[2]
CODE = ("configs", "scripts", "src")
DOCUMENTS = "docs"  # the only place that a later commit may change
TOP = ":(glob)*"  # what lies directly in the project, for Git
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
IDENTITY = ("clean", "trees", "files", "environment")
SENSITIVE = ("A3", "chemotaxis")  # their last digits differ most often
FIXED_KEY = sha256(b"expansion-trial-draw").hexdigest()  # known to everybody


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


def arithmetic() -> str:
    """The last digits of four fixed solutions. Takes about half a second.

    Two computers that agree here will usually give the same digests. If they do not
    agree, the digests of true answers have to differ, although no number does by more
    than its last digits.
    """
    found = sha256()
    for name in SENSITIVE:
        rows = [e for e in holdout.draw(SYSTEMS[name], FIXED_KEY) if e.split == "test"]
        run = integrate(SYSTEMS[name], "canonical", rows[:2])
        for k in sorted(run.outputs):
            found.update(run.outputs[k].tobytes())
    return found.hexdigest()[:16]


def environment() -> dict[str, str]:
    """The versions that decide a number, and the last digits that they give here."""
    library = np.show_config("dicts")["Build Dependencies"]["blas"]
    return {
        "python": platform.python_version(),
        **{k: metadata.version(k) for k in PACKAGES},
        "machine": f"{platform.system()} {platform.machine()}",
        "matrix library": f"{library['name']} {library['version']}",
        "arithmetic": arithmetic(),
    }


def _git(root: Path, *words: str) -> list[str]:
    done = subprocess.run(
        ["git", "-C", str(root), *words], capture_output=True, text=True, check=True
    )
    return done.stdout.splitlines()


def _importable(name: str) -> bool:
    """Could Python take this ignored file for a module?

    It writes the files in ``__pycache__`` itself and checks them against their source.
    """
    path = Path(name)
    known = path.name.endswith(tuple(machinery.all_suffixes()))
    return known and "__pycache__" not in path.parts


def changes(root: Path = ROOT) -> list[str]:
    """Files that differ from the commit, and files that Git was told not to look at.

    Untracked files count, because Python could import them. So does an ignored file at
    the top or in a folder with code if it could be a module, such as a compiled one
    that takes the place of another.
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
    where = [t for t in CODE if (root / t).is_dir()]
    ignored = _git(
        root,
        *("ls-files", "--others", "--ignored", "--exclude-standard", "--"),
        *(TOP, *where),
    )
    return found + hidden + [name for name in ignored if _importable(name)]


def _named(commit: object, root: Path) -> str:
    """A commit that this checkout holds. The name often comes from a file."""
    if commit == "HEAD":
        return "HEAD"
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"{commit!r} is no full name of a commit")
    try:
        _git(root, "cat-file", "-e", f"{commit}^{{commit}}")
    except subprocess.CalledProcessError:
        raise ValueError(f"commit {commit} is not in this checkout; fetch it") from None
    return commit


def trees(commit: str = "HEAD", root: Path = ROOT) -> dict[str, str]:
    """Git's digests of everything at the top of a commit, without the documents."""
    lines = _git(root, "ls-tree", _named(commit, root))
    listed = [line.split(maxsplit=3) for line in lines]
    return {name: digest for _, _, digest, name in listed if name != DOCUMENTS}


def revision(root: Path = ROOT) -> dict:
    """The commit, what it holds, and whether the checkout is exactly it.

    Without Git, or for a copy inside another repository, nothing is known.
    """
    try:
        (top,) = _git(root, "rev-parse", "--show-toplevel")
        if not Path(top).samefile(root):
            raise ValueError("a copy inside another repository")
        (commit,) = _git(root, "rev-parse", "HEAD")
        return {
            "commit": commit,
            "clean": not changes(root),
            "trees": trees(root=root),
        }
    except (OSError, ValueError, subprocess.CalledProcessError):
        return {"commit": None, "clean": None, "trees": {}}


def ask(commit: str, question: str, *words: str) -> object:
    """What the code of a certain commit answers, as JSON, in a copy of its own.

    So nobody has to take the word of the present code for what an earlier one does.
    """
    copy = ["git", "-C", str(ROOT), "archive", "--format=tar", _named(commit, ROOT)]
    try:
        packed = subprocess.run([*copy, *CODE], capture_output=True, check=True).stdout
    except subprocess.CalledProcessError:
        raise ValueError(f"commit {commit} does not hold {', '.join(CODE)}") from None
    with TemporaryDirectory() as folder:
        with tarfile.open(fileobj=io.BytesIO(packed)) as archive:
            archive.extractall(folder, filter="data")
        done = subprocess.run(
            [sys.executable, "-c", question, *words],
            cwd=folder,
            env=os.environ | {"PYTHONPATH": f"{folder}/src{os.pathsep}{folder}"},
            capture_output=True,
            text=True,
        )
    if done.returncode:
        said = done.stderr.strip().splitlines() or ["no reason given"]
        raise ValueError(f"the code of commit {commit} stops: {said[-1]}")
    return json.loads(done.stdout)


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


def identity() -> dict:
    """The code and environment without the commit, for a file that can be repeated."""
    now = record()
    return {k: now[k] for k in IDENTITY}


# ------------------------------------------------------------------------ comparison
def usable(before: object) -> bool:
    """Is this a complete record, with or without its commit?"""
    if not isinstance(before, Mapping) or before.keys() - {"commit"} != {*IDENTITY}:
        return False
    parts = (before[p] for p in ("files", "environment", "trees"))
    return all(isinstance(p, Mapping) for p in parts)


def _changed(before: Mapping, now: Mapping) -> list[str]:
    return [k for k in sorted({*before, *now}) if before.get(k) != now.get(k)]


def environment_changes(before: Mapping, now: Mapping | None = None) -> list[str]:
    """What is different about the computer and its libraries, in words."""
    now = record() if now is None else now
    a, b = before["environment"], now["environment"]
    return [
        f"{k} was {a.get(k, 'absent')} and is {b.get(k, 'absent')}"
        for k in _changed(a, b)
    ]


def code_changes(before: Mapping, now: Mapping | None = None) -> list[str]:
    """What is different about the code, in words, from the two records alone."""
    now = record() if now is None else now
    known = _changed(before["files"], now["files"])
    rest = [
        k
        for k in _changed(before["trees"], now["trees"])
        if not any(name.startswith(f"{k}/") for name in known)
    ]
    return [f"{k} has changed" for k in known + rest]


def differences(
    before: object, now: Mapping | None = None, same_computer: bool = True
) -> list[str]:
    """What has changed since a record was made, in words. Empty if nothing has.

    The commit itself may differ, as long as only documents have changed. Whoever
    repeats a study may use another computer, so that can be left out.
    """
    if not usable(before):
        return ["the earlier record of the code is not complete"]
    computer = environment_changes(before, now) if same_computer else []
    return code_changes(before, now) + computer


def changed_files(commit: str, root: Path = ROOT) -> list[str]:
    """Every file outside the documents that differs from an earlier commit."""
    names = ("diff", "--name-only", "--no-renames", _named(commit, root), "--")
    return sorted(_git(root, *names, ".", f":(exclude){DOCUMENTS}"))


def unfit(state: Mapping) -> str:
    """Why this checkout cannot be used for a formal step, or nothing."""
    if state["commit"] is None:
        return "this folder is no Git checkout; use one of the agreed commit"
    if not state["clean"]:
        found = changes()
        more = f" and {len(found) - 1} more" if len(found) > 1 else ""
        named = f" ({found[0]}{more})" if found else ""
        return (
            f"the checkout differs from its commit{named}; commit, move or delete what "
            "does not belong there, or use a fresh checkout"
        )
    return ""
