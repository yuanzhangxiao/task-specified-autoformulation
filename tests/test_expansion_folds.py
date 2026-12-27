"""What internal halves keep: comparisons, contrasts, whole factorials and ranges."""

import json
from collections import Counter
from itertools import product
from types import SimpleNamespace

import pytest

from autoformalism.benchmarks.expansion import accuracy, clauses, folds, release
from autoformalism.benchmarks.expansion.events import event_knots, training
from autoformalism.benchmarks.expansion.observe import thin
from autoformalism.benchmarks.expansion.simulate import solve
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
    assert whole["start_pairs"] == starts and whole["planned_comparisons"] == 15
    assert len(whole["factorials"]) == (2 if key == "A7" else 0)


@pytest.mark.parametrize("key", SYSTEMS)
def test_alternating_halves_lose_comparisons_that_grouped_halves_keep(key):
    order = [r["trajectory_id"] for r in _rows(key)]
    halves = [_audit(key, fit) for fit in folds.alternating(order).values()]
    assert min(h["planned_comparisons"] for h in halves) == 0
    assert not any(h["factorials"] for h in halves)
    groups = folds.grouped(SYSTEMS[key])
    kept = [_audit(key, fit) for fit in groups.values()]
    assert sorted(h["planned_comparisons"] for h in kept) == [7, 8]  # all fifteen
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


# ---------------------------------------------------------- the order of the channels
@pytest.mark.parametrize("scheme", ["alternating", "grouped"])
def test_the_audit_does_not_depend_on_the_order_of_the_channels(scheme):
    """One reordered row used to hide a whole factorial of A7."""
    rows, system = _rows("A7"), SYSTEMS["A7"]
    order = [r["trajectory_id"] for r in rows]
    halves = (
        folds.alternating(order) if scheme == "alternating" else folds.grouped(system)
    )
    fits = [order, *halves.values()]
    before = [folds.audit(rows, fit) for fit in fits]
    assert len(before[0]["factorials"]) == 2
    for changed in ([1], [0, 3, 8], range(16)):
        mixed = [dict(r) for r in rows]
        for i in changed:
            for role in ("targets", "external_inputs"):
                mixed[i][role] = dict(reversed(mixed[i][role].items()))
        assert [folds.audit(mixed, fit) for fit in fits] == before


def test_equal_levels_are_equal_whatever_their_sign_of_zero_or_type():
    def row(x, y):
        return {
            "trajectory_id": f"{x}/{y}",
            "targets": {"level": [1.0, 1.0]},
            "external_inputs": {"x": [0.0, x], "y": [0.0, y]},
        }

    rows = [row(x, y) for x, y in product((0.0, 1.0), (2.0, 3.0))]
    rows[1]["external_inputs"]["x"] = [-0.0, -0.0]
    rows[2]["external_inputs"]["x"] = [0, 1]
    assert len(folds.factorials(rows)) == 1
    del rows[0]["external_inputs"]["y"]
    for count in (folds.factorials, folds.pairs):
        with pytest.raises(ValueError, match="different channels"):
            count(rows)


# ------------------------------------------------------------------- named contrasts
def _statuses(scheme):
    """Status of every named contrast in both halves, by system and contrast."""
    out = {}
    for key, system in SYSTEMS.items():
        ids = release.opaque_ids(system)
        halves = (
            folds.alternating(sorted(ids, key=ids.get))
            if scheme == "alternating"
            else folds.grouped(system)
        )
        for half, fit in halves.items():
            for r in folds.readable(system, fit):
                out.setdefault((key, r.named), {})[half] = r.status
    return out


def test_named_contrasts_and_planned_comparisons_are_two_counts():
    """The numbers of the review: 12 of 25 and 18 of 25, although all 15 are kept."""
    alternating, grouped = _statuses("alternating"), _statuses("grouped")
    assert len(alternating) == len(grouped) == 25
    whole = [
        sum("complete" in v.values() for v in s.values())
        for s in (alternating, grouped)
    ]
    assert whole == [12, 18]
    assert {k for k, v in grouped.items() if "complete" not in v.values()} == {
        *((k, "order") for k in ONE_INPUT),
        ("A8", "scaling"),
    }
    counts = Counter(v for x in grouped.values() for v in x.values())
    assert counts["start against rest"] == 12 and counts["same history"] == 2
    assert grouped["A8", "scaling"] == {"A": "missing", "B": "same history"}


def test_the_statuses_need_design_names():
    """Public names would match nothing, and everything would look missing."""
    public = describe.public_halves(SYSTEMS["A8"])["A"]["fit"]
    with pytest.raises(ValueError, match="need their design names"):
        folds.readable(SYSTEMS["A8"], public)


@pytest.mark.parametrize("key", ONE_INPUT)
def test_each_half_can_compare_its_shifted_start_with_the_undisturbed_run(key):
    """A separate contrast under its own name, visible in all twelve halves."""
    system, run, rows = SYSTEMS[key], trained(key), _rows(key)
    for fit in folds.grouped(system).values():
        (found,) = (r for r in folds.readable(system, fit) if r.named == "order")
        assert found.status == "start against rest"
        assert found.contrast.key == "order_against_rest"
        assert f"train_{found.contrast.event}" in fit
        kept = [r for r in rows if r["trajectory_id"] in fit]
        scales = accuracy.Fitting.from_rows(kept).scales
        (value,) = clauses.readings(
            system, lambda e, k: run.output(k, e), scales, [found.contrast]
        )
        assert abs(value["value"]) > clauses.NEGLIGIBLE_SD
        assert clauses.informative(found.contrast, value)


def test_a_stand_in_shares_its_history_with_the_missing_run():
    """In A8 the pulse and the step are the same experiment for the first 40 knots."""
    system, run = SYSTEMS["A8"], trained("A8")
    (found,) = (
        r
        for r in folds.readable(system, folds.grouped(system)["B"])
        if r.named == "scaling"
    )
    assert (found.contrast.event, found.contrast.options["later"]) == (
        "pulse_p1",
        "late_increase",
    )
    sd = release.training_sd(system, run)

    def value(contrast, curves):
        return clauses.readings(system, curves, sd, [contrast])[0]["value"]

    named = next(c for c in clauses.CONTRASTS["A8"] if c.key == "scaling")
    clean = lambda e, k: run.output(k, e)  # noqa: E731
    assert (
        value(found.contrast, clean) == value(named, clean) == pytest.approx(1.0044376)
    )

    def other(x, u, law):  # a causal model with other laws, and even with a bypass
        rate = system.rhs(x, u, law)
        rate[2] += 0.004 * (u[0] - 1.0) - 0.1 * x[2]
        return rate

    fake, lookup = (
        SimpleNamespace(key="other", rhs=other),
        {e.event_id: e for e in training(system)},
    )
    curves = {
        n: solve(
            fake,
            "canonical",
            run.time,
            event_knots(system, lookup[f"train_{n}"]),
            system.preparation("canonical"),
            {"method": "RK45", "rtol": 1e-8, "atol": 1e-10},
        )[2]
        for n in ("zero", "step_p1", "pulse_p1", "late_increase")
    }
    model = lambda e, k: curves[e.removeprefix("train_")]  # noqa: E731
    assert value(found.contrast, model) == value(named, model) != value(named, clean)


@pytest.mark.parametrize("key", SYSTEMS)
def test_readings_of_a_whole_run_have_no_stand_in(key):
    """After the shared history ends, a pulse is no substitute for a held input."""
    system = SYSTEMS[key]
    for fit in folds.grouped(system).values():
        for r in folds.readable(system, fit):
            named = next(c for c in clauses.CONTRASTS[key] if c.key == r.named)
            if clauses.MEASURES[named.measure].window is None:
                assert r.status != "same history"
            if r.status == "complete":
                assert r.contrast == named
            if r.contrast is not None:
                runs = {f"train_{n}" for n in folds._runs(r.contrast)}
                assert runs <= set(fit)


# --------------------------------------------------------------------- registration
def test_the_registered_halves_are_the_ones_the_code_produces():
    registered = json.loads(folds.REGISTERED.read_text())
    assert registered == json.loads(json.dumps(describe.registration()))
    assert registered["scored_events"] == 135  # alternating halves score 144
    for key, halves in registered["halves"].items():
        a, b = (halves[h] for h in "AB")
        names = {f"train_{i:02d}" for i in range(1, 17)}
        assert set(a["fit"]) | set(a["forecast"]) == names
        assert not set(a["fit"]) & set(a["forecast"])
        (rest,) = set(a["fit"]) & set(b["fit"])
        assert rest == release.opaque_ids(SYSTEMS[key])[folds.ANCHOR]
        assert sorted((len(a["forecast"]), len(b["forecast"]))) == [7, 8]


def test_pooled_halves_weight_every_scored_event_equally():
    """Eight and seven events of one system count as fifteen, not as two halves."""

    def record(system, i, error):
        flags = {"start_outside": False, "command_outside": False, "fallback": False}
        base = {"system": system, "event": f"train_{i}", "status": "valid"}
        return base | flags | {"nmse": error, "raw_nmse": error}

    first = [record("s", i, 1.0) for i in range(8)]
    second = [record("s", i, 16.0) for i in range(8, 15)]
    other = [record("t", i, 2.0) for i in range(15)]
    found = accuracy.suite([*first, *second, *other], {"s": "f", "t": "g"})
    assert found["systems"]["s"]["all"]["nmse"] == pytest.approx((8 + 7 * 16) / 15)
    assert found["suite"]["all"]["nmse"] == pytest.approx((8.0 + 2.0) / 2)


def test_the_report_covers_both_halves_and_the_public_test_schedule():
    system = SYSTEMS["A7"]
    rows, public = describe.split_rows(system), describe.public_halves(system)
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
