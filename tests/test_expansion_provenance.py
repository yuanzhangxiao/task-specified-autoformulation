"""Which code made a study, and the largest possible values that no prompt can state."""

import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.benchmarks.expansion import holdout, ranges
from autoformalism.benchmarks.expansion.candidates import tier_outputs
from autoformalism.benchmarks.expansion.simulate import integrate
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS
from autoformalism.benchmarks.expansion.text import formal_reading, prompt
from scripts.benchmark_expansion import provenance, study
from tests.expansion_runs import held, trained

# Project modules that a file in scope imports although they decide no schedule, packet,
# truth or score: the export round trip, the frozen intake and a design record. The
# commit covers them.
COMMIT_ONLY = {
    "src/autoformalism/__init__.py",
    "src/autoformalism/data/models.py",
    "src/autoformalism/expressions/__init__.py",
    "src/autoformalism/fitting/__init__.py",
    "src/autoformalism/research/formal_contract.py",
    "src/autoformalism/schemas/__init__.py",
    "src/autoformalism/schemas/base.py",
    "scripts/formal_tasks/prepare.py",
    "scripts/graph_release/release.py",
}
NOT_FOR_A_STUDY = {"qualify.py", "describe.py", "invented_example.py"}


# ------------------------------------------------------------------ the code of a study
def _imported(path: Path) -> set[str]:
    """Project files that a file names in its imports."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [f"{node.module}.{a.name}" for a in node.names]
        else:
            continue
        for name in names:
            parts = name.split(".")
            for base in (provenance.ROOT / "src", provenance.ROOT):
                for end in (len(parts), len(parts) - 1):
                    here = base.joinpath(*parts[:end])
                    options = (here.with_suffix(".py"), here / "__init__.py")
                    known = [p for p in options if p.is_file()] if end else []
                    if known:
                        found.add(known[0].relative_to(provenance.ROOT).as_posix())
                        break
    return found


def test_the_manifest_covers_what_a_study_uses():
    """A helper that a script starts to use has to enter the scope or the list here."""
    files = provenance.files()
    used = set()
    for name in files:
        script = "expansion" in name and name.endswith(".py")
        if script and Path(name).name not in NOT_FOR_A_STUDY:
            used |= _imported(provenance.ROOT / name)
    used = {n for n in used if Path(n).name != "__init__.py" or n in COMMIT_ONLY}
    assert used - set(files) <= COMMIT_ONLY
    for entry in ("custodian", "evaluate", "lock_schedules", "package", "repeat"):
        assert f"scripts/benchmark_expansion/{entry}.py" in files
    assert {p for p in files if p.startswith("configs/")} == {
        "configs/phase_c_expansion_grouped_halves.json",
        "configs/phase_c_expansion_run_grid.csv",
    }


def test_a_file_that_is_missing_from_the_scope_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="is missing in"):
        provenance.files(tmp_path)


UNKNOWN = {"commit": None, "clean": None, "trees": {}}


@pytest.fixture
def checkout(tmp_path):
    """A small repository with code, a top-level module, a document and a switch."""
    root = tmp_path.resolve()

    def git(*words):
        name = ["-c", "user.name=x", "-c", "user.email=x@example.org"]
        subprocess.run(["git", *name, *words], cwd=root, check=True)

    assert provenance.revision(root) == UNKNOWN  # no repository yet
    git("init", "-q")
    for name in ("src/a.py", "b.py", "docs/notes.md"):
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text("1")
    (root / ".gitignore").write_text("output/\n__pycache__/\n*.pyc\n*.so\n*.txt\n")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    return root, git


def test_a_clean_checkout_is_told_from_a_changed_one(checkout):
    root, _ = checkout
    found = provenance.revision(root)
    assert len(found["commit"]) == 40 and found["clean"] is True
    assert found["trees"].keys() == {".gitignore", "b.py", "src"}
    assert provenance.trees(found["commit"], root) == found["trees"]
    (root / "output").mkdir()
    (root / "output" / "b.py").write_text("ignored")
    (root / "src" / "__pycache__").mkdir()
    (root / "src" / "__pycache__" / "a.cpython-312.pyc").write_text("by Python")
    (root / "src" / "notes.pyc.txt").write_text("no module")
    assert provenance.revision(root)["clean"] is True
    (root / "numpy.py").write_text("Python would import this one")
    assert provenance.revision(root) == found | {"clean": False}
    assert provenance.changes(root) == ["numpy.py"]
    (root / "numpy.py").unlink()
    (root / "src" / "a.py").write_text("2")
    assert provenance.revision(root)["clean"] is False
    (root / "copy").mkdir()  # an unpacked archive inside another project
    assert provenance.revision(root / "copy") == UNKNOWN


@pytest.mark.parametrize("switch", ["--assume-unchanged", "--skip-worktree"])
def test_a_file_that_git_was_told_to_ignore_is_found(checkout, switch):
    root, git = checkout
    git("update-index", switch, "src/a.py")
    (root / "src" / "a.py").write_text("2")  # git status does not show this
    assert provenance.changes(root) == ["src/a.py"]
    assert provenance.revision(root)["clean"] is False


@pytest.mark.parametrize("name", ["statistics.pyc", "src/statistics.pyc", "src/a.so"])
def test_an_ignored_file_that_python_would_import_counts(checkout, name):
    """Such a file could take the place of Python's own module without a trace."""
    root, _ = checkout
    (root / name).write_text("compiled")
    status = ["git", "-C", f"{root}", "status", "--porcelain"]
    assert not subprocess.run(status, capture_output=True, check=True).stdout
    assert provenance.changes(root) == [name]
    assert provenance.revision(root)["clean"] is False


def test_a_correction_names_every_file(checkout):
    """Only the files of the scorer used to be named, the others as "scripts"."""
    root, git = checkout
    before = provenance.revision(root)["commit"]
    for name in ("scripts/forecast.py", "pyproject.toml", "docs/notes.md"):
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text("2")
    (root / "src" / "a.py").rename(root / "src" / "c.py")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    assert provenance.changed_files(before, root) == [
        "pyproject.toml",
        "scripts/forecast.py",
        "src/a.py",
        "src/c.py",
    ]
    with pytest.raises(ValueError, match="is not in this checkout; fetch it"):
        provenance.changed_files("0" * 40, root)
    for commit in (None, "main", before[:12], f"--output={root}/x"):
        with pytest.raises(ValueError, match="is no full name of a commit"):
            provenance.changed_files(commit, root)
    assert not (root / "x").exists()


def test_an_earlier_commit_answers_for_itself(checkout, monkeypatch):
    """What the announced code draws cannot be asked from a corrected one."""
    root, git = checkout
    monkeypatch.setattr(provenance, "ROOT", root)
    with pytest.raises(ValueError, match="does not hold configs, scripts, src"):
        provenance.ask("HEAD", "print(1)")
    (root / "configs").mkdir()
    (root / "scripts").mkdir()
    (root / "configs" / "x.json").write_text("{}")
    commits = []
    for word in ("old", "new"):
        (root / "scripts" / "x.py").write_text(f"ANSWER = {word!r}\n")
        git("add", ".")
        git("commit", "-q", "-m", word)
        commits.append(provenance.revision(root)["commit"])
    question = "import json, sys; from scripts import x; "
    question += "print(json.dumps([x.ANSWER, *sys.argv[1:]]))"
    assert provenance.ask(commits[0], question, "a", "b") == ["old", "a", "b"]
    assert provenance.ask(commits[1], question) == ["new"]
    with pytest.raises(ValueError, match=f"commit {commits[0]} stops: ValueError: no"):
        provenance.ask(commits[0], "raise ValueError('no')")


def test_only_a_commit_that_changes_code_counts(checkout):
    """Publishing a digest by a commit used to block every later step."""
    root, git = checkout

    def record():
        return {**provenance.revision(root), "files": {}, "environment": {}}

    before = record()
    (root / "docs" / "notes.md").write_text("the digest is ...")
    git("commit", "-q", "-am", "publish")
    after = record()
    assert after["commit"] != before["commit"] and after["clean"] is True
    assert provenance.differences(before, after) == []
    (root / "src" / "helper.py").write_text("not in the list of files")
    git("add", ".")
    git("commit", "-q", "-m", "code")
    assert provenance.differences(before, record()) == ["src has changed"]
    git("revert", "--no-edit", "-n", "HEAD")
    git("commit", "-q", "-m", "back")
    assert provenance.differences(before, record()) == []
    (root / "numpy.py").write_text("beside the project")
    git("add", ".")
    git("commit", "-q", "-m", "a module at the top")
    assert provenance.differences(before, record()) == ["numpy.py has changed"]


def test_the_words_for_an_unfit_checkout(monkeypatch):
    assert provenance.unfit({"commit": "a", "clean": True}) == ""
    assert "no Git checkout" in provenance.unfit({"commit": None, "clean": None})
    monkeypatch.setattr(provenance, "changes", lambda: ["src/x.py", "y.md", "z.md"])
    words = provenance.unfit({"commit": "a", "clean": False})
    assert "differs from its commit (src/x.py and 2 more); commit, move or" in words


def test_two_checkouts_cannot_be_mixed(monkeypatch):
    """The virtual environment can point to the package of another checkout."""
    elsewhere = SimpleNamespace(__file__="/elsewhere/autoformalism/x.py", __spec__=None)
    monkeypatch.setitem(sys.modules, "autoformalism.x", elsewhere)
    with pytest.raises(ValueError, match=r"autoformalism\.x is loaded from /else"):
        provenance.record()
    with pytest.raises(ValueError, match=r"two checkouts are mixed: autoform"):
        study.load(Path("nowhere"))
    monkeypatch.undo()
    assert provenance.record()["files"]


@pytest.mark.parametrize(
    "place",
    [
        "work/scratch/src/autoformalism/x.py",  # a scratch copy that Git ignores
        ".venv/lib/python3.12/site-packages/autoformalism/x.py",  # an old installation
        "src/autoformalism/benchmarks/expansion/scoring.py",  # another file of ours
    ],
)
def test_a_second_copy_inside_the_checkout_is_no_part_of_it(monkeypatch, place):
    """It used to count as ours, with the digests of the files that did not run."""
    file = str(provenance.ROOT / place)
    module = SimpleNamespace(__file__=file, __spec__=None)
    monkeypatch.setitem(sys.modules, "autoformalism.x", module)
    assert provenance.foreign() == f"autoformalism.x is loaded from {file}"
    right = f"{provenance.ROOT}/src/autoformalism/benchmarks/expansion/scoring.py"
    assert provenance._at_home("autoformalism.benchmarks.expansion.scoring", right)
    assert not provenance._at_home("scripts.benchmarks.expansion.scoring", right)
    package = f"{provenance.ROOT}/src/autoformalism/__init__.py"
    assert provenance._at_home("autoformalism", package)


def test_code_from_the_current_folder_is_found(tmp_path):
    """``scripts`` has no __init__ file, so Python looks into the current folder."""
    name = "scripts/formal_evaluation"
    shutil.copytree(provenance.ROOT / name, tmp_path / name)
    ask = "from scripts.benchmark_expansion import package, provenance as p"
    done = subprocess.run(
        [sys.executable, "-c", f"{ask}; print(p.foreign())"],
        cwd=tmp_path,
        env=os.environ | {"PYTHONPATH": f"{provenance.ROOT}/src:{provenance.ROOT}"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "scripts.formal_evaluation" in done.stdout
    assert tmp_path.resolve().name in done.stdout


def test_differences_are_named_and_a_broken_record_is_no_agreement():
    now = provenance.record()
    assert provenance.differences(now) == []
    assert provenance.differences(now | {"commit": "0" * 40, "clean": False}) == []
    now["files"]["scripts/a.py"] = "0"
    now["environment"]["python"] = "2.7"
    now["trees"] |= {"src": "0", "scripts": "0", "pyproject.toml": "0"}
    python = provenance.record()["environment"]["python"]
    code = ["scripts/a.py has changed", "pyproject.toml has changed", "src has changed"]
    computer = [f"python was 2.7 and is {python}"]
    assert provenance.differences(now) == code + computer
    assert provenance.differences(now, same_computer=False) == code
    for broken in (None, {}, [], {"files": {}}, provenance.record() | {"files": None}):
        assert provenance.differences(broken) == [
            "the earlier record of the code is not complete"
        ]


def test_the_identity_leaves_out_the_commit_only():
    now, same = provenance.record(), provenance.identity()
    assert "commit" not in same and now == same | {"commit": now["commit"]}
    assert provenance.usable(now) and provenance.usable(same)
    assert not provenance.usable(same | {"x": 1})
    names = {"python", "numpy", "scipy", "pydantic", "machine"}
    assert same["environment"].keys() == names | {"matrix library", "arithmetic"}


# -------------------------------------------------------------- largest possible values
def test_only_the_meaning_of_a_quantity_gives_an_upper_bound():
    found = {
        (key, tier): ranges.upper_bounds(system, tier, "named")
        for key, system in SYSTEMS.items()
        for tier in ("hard", "easy", "swap")
        if getattr(system, tier)
    }
    assert {k: v for k, v in found.items() if v} == {
        ("A8", "hard"): {"infectious_fraction": 1.0},
        ("A8", "easy"): {"infectious_fraction": 1.0, "exposed_fraction": 1.0},
        ("A8", "swap"): {"infectious_fraction": 1.0, "susceptible_fraction": 1.0},
        ("chemotaxis", "hard"): {"kinase_activity": 1.0},
        ("chemotaxis", "easy"): {"kinase_activity": 1.0, "methylation_level": 4.0},
    }
    for system in SYSTEMS.values():  # every fraction has the bound, whatever its tier
        for k in system.measurable:
            q = system.quantity(k)
            assert (q.unit == "fraction") <= (q.most == 1.0)


def test_the_bounds_are_the_same_under_every_name():
    for key in ("A8", "chemotaxis"):
        system = SYSTEMS[key]
        for tier in ("hard", "easy"):
            named, *others = (
                list(ranges.upper_bounds(system, tier, n).values())
                for n in ("named", "anonymous", "renamed")
            )
            assert all(v == named for v in others)
    assert ranges.upper_bounds(SYSTEMS["A8"], "hard", "anonymous") == {"v01": 1.0}


def test_no_prompt_states_an_upper_bound_so_it_decides_nothing():
    """If a text or the task schema ever says it, the count can become a rule."""
    system = SYSTEMS["chemotaxis"]
    for naming in ("named", "anonymous", "renamed"):
        text = prompt(system, naming, "hard")
        assert "always positive" in text and "between 0 and 1" not in text
        (target, *_) = formal_reading(system, naming, "hard")["channels"]
        assert target["domain"] == "positive"
    assert "fraction" not in prompt(system, "anonymous", "hard")


def test_a_bound_itself_is_a_possible_value():
    one = {"a": np.array([0.2, 1.0]), "b": np.array([5.0, 9.0])}
    assert ranges.beyond(one, {"a": 1.0}) == {}
    more = {"a": np.array([0.2, 1.0, 1.5, 1.2])}
    assert ranges.beyond(more, {"a": 1.0}) == {
        "a": {"bound": 1.0, "samples": 2, "largest": 1.5}
    }
    assert ranges.beyond({}, {"a": 1.0}) == {}  # a refused format has no curve


@pytest.mark.parametrize("key", ["A8", "chemotaxis"])
def test_every_true_curve_stays_inside_its_range(key):
    system = SYSTEMS[key]
    outputs = {k for t in ("hard", "easy", "swap") for k in getattr(system, t)}
    for law in LAWS:
        runs = [trained(key, law), held(key, law)]
        drawn = holdout.draw(system, "throwaway key " + "0" * 32)
        runs.append(integrate(system, law, drawn))
        for run in runs:
            for k in outputs:
                q, y = system.quantity(k), run.outputs[k]
                assert y.max() <= q.most
                assert y.min() > 0 or q.domain == "nonnegative"


def test_the_table_lists_every_output_of_every_presentation():
    rows = [r for s in SYSTEMS.values() for r in ranges.declared(s)]
    size = sum(
        3 * len(tier_outputs(s, t))
        for s in SYSTEMS.values()
        for t in ("hard", "easy", "swap")
        if getattr(s, t)
    )
    assert len(rows) == size == 96
    bounded = [r for r in rows if r["upper_bound"] != "none"]
    assert {r["upper_bound_is"] for r in bounded} == {"allowed"}
    assert {
        r["lower_bound_is"] for r in rows if r["quantity"] == "kinase_activity"
    } == {"excluded"}
    assert all(
        r["unit_in_the_prompt"] == "" for r in rows if r["naming"] == "anonymous"
    )
