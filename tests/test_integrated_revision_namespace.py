"""The history-based constructor must coexist with the earlier scalar revision code."""

from pathlib import Path

from autoformalism.staged_topology import content_hash
from scripts import integrated_revision as legacy
from scripts import run_integrated_training as original
from scripts.information_revision import checks, method, resolution, single


def test_original_training_still_binds_the_standalone_module():
    """Check actual resolution, the previous cost policy and the old source receipt."""
    module = Path(original.__file__).with_name("integrated_revision.py")
    assert original.edits is legacy
    assert Path(legacy.__file__).resolve() == module.resolve()
    assert (
        original._policy(1, 6)["max_trials_per_parent"] == legacy.policy.MAX_FILTERS + 1
    )
    assert original._identity()["entrypoints"][module.name] == content_hash(
        module.read_text()
    )


def test_new_solver_is_a_distinct_unambiguous_package():
    directory = Path(single.__file__).parent
    assert not directory.with_suffix(".py").exists()
    assert checks.resolution is resolution
    assert method.version()["name"] == method.METHOD
    assert not hasattr(legacy, "single")
