"""Which code made a study, and the largest possible values that no prompt can state."""

import ast
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.benchmarks.expansion import holdout, ranges
from autoformalism.benchmarks.expansion.candidates import tier_outputs
from autoformalism.benchmarks.expansion.simulate import integrate
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS
from autoformalism.benchmarks.expansion.text import formal_reading, prompt
from scripts.benchmark_expansion import provenance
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
    for entry in ("custodian", "evaluate", "lock_schedules", "package", "study"):
        assert f"scripts/benchmark_expansion/{entry}.py" in files
    assert {p for p in files if p.startswith("configs/")} == {
        "configs/phase_c_expansion_grouped_halves.json",
        "configs/phase_c_expansion_run_grid.csv",
    }


def test_a_file_that_is_missing_from_the_scope_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="is missing in"):
        provenance.files(tmp_path)


def test_a_clean_checkout_is_told_from_a_changed_one(tmp_path):
    def git(*words):
        name = ["-c", "user.name=x", "-c", "user.email=x@example.org"]
        subprocess.run(["git", *name, *words], cwd=tmp_path, check=True)

    root = tmp_path.resolve()
    assert provenance.revision(root) == {"commit": None, "clean": None}
    git("init", "-q")
    (tmp_path / "a.py").write_text("1")
    (tmp_path / ".gitignore").write_text("output/\n")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    found = provenance.revision(root)
    assert len(found["commit"]) == 40 and found["clean"] is True
    (tmp_path / "output").mkdir()
    (tmp_path / "output" / "b.py").write_text("ignored")
    assert provenance.revision(root)["clean"] is True
    (tmp_path / "numpy.py").write_text("Python would import this one")
    assert provenance.revision(root) == found | {"clean": False}
    (tmp_path / "numpy.py").unlink()
    (tmp_path / "a.py").write_text("2")
    assert provenance.revision(root)["clean"] is False
    (tmp_path / "copy").mkdir()  # an unpacked archive inside another project
    assert provenance.revision(root / "copy") == {"commit": None, "clean": None}


def test_the_words_for_an_unfit_checkout():
    assert provenance.unfit({"commit": "a", "clean": True}) == ""
    assert "fresh" in provenance.unfit({"commit": "a", "clean": False})
    assert "Git checkout" in provenance.unfit({"commit": None, "clean": None})


def test_two_checkouts_cannot_be_mixed(monkeypatch):
    """The virtual environment can point to the package of another checkout."""
    elsewhere = SimpleNamespace(__file__="/elsewhere/src/autoformalism/__init__.py")
    monkeypatch.setattr(provenance, "autoformalism", elsewhere)
    provenance._record.cache_clear()
    with pytest.raises(RuntimeError, match="set PYTHONPATH to one checkout"):
        provenance.record()
    monkeypatch.undo()
    assert provenance.record()["files"]


def test_differences_are_named_and_a_broken_record_is_no_agreement():
    now = provenance.record()
    assert provenance.differences(now) == []
    now["files"]["a"] = "0"
    now["environment"]["python"] = "2.7"
    assert provenance.differences(now) == [
        "a has changed",
        f"python: 2.7 is now {provenance.record()['environment']['python']}",
    ]
    for broken in (None, {}, [], {"files": {}}, provenance.record() | {"files": None}):
        assert provenance.differences(broken) == [
            "the earlier record of the code is not complete"
        ]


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
