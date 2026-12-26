"""What internal halves keep: matched contrasts, whole factorials and ranges."""

import pytest

from autoformalism.benchmarks.expansion import folds, release
from autoformalism.benchmarks.expansion.events import training
from autoformalism.benchmarks.expansion.observe import thin
from autoformalism.benchmarks.expansion.systems import SYSTEMS
from scripts.benchmark_expansion import describe, package
from tests.expansion_runs import trained

ONE_INPUT = ("A1", "A2", "A3", "A4", "A5", "A6")


def _rows(key):
    """Training rows in the order in which a learner receives them."""
    system, ids = SYSTEMS[key], release.opaque_ids(SYSTEMS[key])
    rows = release.event_rows(system, trained(key), training(system), "hard")
    return sorted(rows, key=lambda r: ids[r["trajectory_id"]])


def _audit(key, fit):
    controls = {e.event_id: e.control for e in training(SYSTEMS[key]) if e.control}
    return folds.audit(_rows(key), fit, controls)


@pytest.mark.parametrize(
    ("key", "pairs", "returned", "disjoint", "starts"),
    [
        *((k, 91, 21, 3, 3) for k in ONE_INPUT),
        ("A7", 25, 4, 3, 2),
        ("A8", 120, 28, 4, 0),
        ("chemotaxis", 120, 10, 2, 0),
    ],
)
def test_counts_of_the_whole_training_set(key, pairs, returned, disjoint, starts):
    """The numbers of an audit that was written separately."""
    whole = _audit(key, [r["trajectory_id"] for r in _rows(key)])
    assert (whole["input_pairs"], whole["returned_pairs"]) == (pairs, returned)
    assert whole["disjoint_returned_pairs"] == disjoint
    assert whole["start_pairs"] == starts and whole["planned_contrasts"] == 15
    assert len(whole["factorials"]) == (2 if key == "A7" else 0)


@pytest.mark.parametrize("key", SYSTEMS)
def test_alternating_halves_lose_contrasts_that_grouped_halves_keep(key):
    order = [r["trajectory_id"] for r in _rows(key)]
    halves = [_audit(key, fit) for fit in folds.alternating(order).values()]
    assert min(h["planned_contrasts"] for h in halves) == 0
    assert not any(h["factorials"] for h in halves)
    groups = folds.grouped(SYSTEMS[key])
    kept = [_audit(key, fit) for fit in groups.values()]
    assert sorted(h["planned_contrasts"] for h in kept) == [7, 8]  # all fifteen
    assert all(h["returned_pairs"] >= 2 for h in kept)
    assert [len(h["factorials"]) for h in kept] == ([1, 1] if key == "A7" else [0, 0])
    assert len({h["start_levels"] for h in kept}) == 1


@pytest.mark.parametrize("key", SYSTEMS)
def test_grouped_halves_score_every_event_once_except_the_undisturbed_run(key):
    names = {e.event_id for e in training(SYSTEMS[key])}
    first, second = (set(v) for v in folds.grouped(SYSTEMS[key]).values())
    assert first & second == {folds.ANCHOR} and first | second == names
    omitted = [*(names - first), *(names - second)]
    assert len(omitted) == len(set(omitted)) == 15


def test_ranges_that_an_omitted_event_leaves():
    order = [r["trajectory_id"] for r in _rows("A3")]
    first, second = (_audit("A3", v) for v in folds.alternating(order).values())
    assert first["start_outside"] == [] and first["start_levels"] == 3
    assert second["start_levels"] == 1  # this half never sees another start
    assert second["start_outside"] == [
        "train_initial_output_a",
        "train_initial_output_b",
    ]
    grouped = [_audit("A8", v) for v in folds.grouped(SYSTEMS["A8"]).values()]
    assert not any(h["command_outside"] for h in grouped)
    rivalry = [_audit("A7", v) for v in folds.grouped(SYSTEMS["A7"]).values()]
    assert sum(len(h["command_outside"]) for h in rivalry) == 3


def test_thinned_packets_can_be_audited_too():
    """Starts and inputs are complete whatever the readings of the outputs are."""
    clean = package.clean_training(SYSTEMS["A7"], trained("A7"), "hard")
    for fit in folds.grouped(SYSTEMS["A7"]).values():
        whole, sparse = (
            folds.audit(s.model_dump(mode="json")["rows"], fit)
            for s in (clean, thin(clean, 4))
        )
        assert whole == sparse


def test_a_false_factorial_or_an_unknown_event_is_not_accepted():
    rows = _rows("A7")
    whole = [r["trajectory_id"] for r in rows]
    corners = folds.factorials(rows)
    for corner in {name for f in corners for name in f}:
        kept = [r for r in rows if r["trajectory_id"] != corner]
        assert len(folds.factorials(kept)) == (0 if corner == folds.ANCHOR else 1)
    with pytest.raises(ValueError, match="must be training events"):
        _audit("A7", [*whole, "test_x"])


def test_the_report_covers_both_halves_and_the_public_test_schedule():
    system = SYSTEMS["A7"]
    rows, public = describe.split_rows(system)
    assert [(r["scheme"], r["fitted_half"]) for r in rows] == [
        ("alternating", "A"),
        ("alternating", "B"),
        ("grouped", "A"),
        ("grouped", "B"),
        ("development test schedule", "all 16"),
    ]
    keys = ("scored_events", "scored_start_outside", "scored_command_outside")
    assert [rows[-1][k] for k in keys] == [6, 2, 2]
    ids = release.opaque_ids(system)
    for half, fit in folds.grouped(system).items():
        assert public[half]["fit"] == sorted(ids[n] for n in fit)
        assert sorted(public[half]["fit"] + public[half]["forecast"]) == sorted(
            ids.values()
        )
