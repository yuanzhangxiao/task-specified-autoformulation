"""Clause records: what the text states, and three findings that are never merged."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.benchmarks.expansion import clauses, consequences, release
from autoformalism.benchmarks.expansion.events import event_knots, training
from autoformalism.benchmarks.expansion.simulate import initial_state, solve
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS, Rivalry
from scripts.benchmark_expansion import describe
from scripts.graph_release.topology import Fact, Graph
from tests.expansion_runs import trained

LOOSE = {"method": "RK45", "rtol": 1e-8, "atol": 1e-10}


def _truth(key, law="canonical"):
    run = trained(key, law)
    return clauses.readings(
        SYSTEMS[key],
        lambda event, output: run.output(output, event),
        release.training_sd(SYSTEMS[key], run),
    )


def _replay(key, curves):
    """Outcomes of any set of training curves, by contrast."""
    system = SYSTEMS[key]
    sd = release.training_sd(system, trained(key))
    rows = clauses.compare(system, _truth(key), clauses.readings(system, curves, sd))
    return {r["contrast"]: r for r in rows}


def _labels(key, found):
    """Behaviour of every stated condition, by its kind."""
    rows = clauses.evidence(SYSTEMS[key], list(found.values()))
    return {(r["sentence"], r["kind"]): r["behaviour"] for r in rows}


# ---------------------------------------------------------------------- the records
@pytest.mark.parametrize("key", SYSTEMS)
def test_every_sentence_and_requirement_has_one_record(key):
    system, records = SYSTEMS[key], clauses.CLAUSES[key]
    assert [c.sentence for c in records] == list(range(len(system.clause_named)))
    covered = [i for c in records for i in c.requirements]
    assert covered == list(range(len(system.requirements)))
    known = {c.key for c in clauses.CONTRASTS[key]}
    assert len(known) == len(clauses.CONTRASTS[key])
    used = {k for c in records for x in c.conditions for k in x.contrasts}
    used |= {k for c in records for k in c.beyond_contrasts}
    assert used == known
    for c in records:
        assert c.unresolved and c.conditions
        assert bool(c.beyond) == bool(c.beyond_contrasts)
        silent = {x.kind for x in c.conditions if not x.contrasts}
        assert silent <= {"identity", "exclusive"}  # no response speaks to these


def test_a_missing_bypass_is_required_only_where_the_text_says_only():
    """Three clauses used to demand this although their sentence does not."""
    for key, system in SYSTEMS.items():
        for c in clauses.CLAUSES[key]:
            stated = " only " in f" {system.clause_named[c.sentence]} "
            assert stated == any(x.kind == "exclusive" for x in c.conditions)


def test_the_table_uses_training_events_and_no_withheld_sentence(tmp_path):
    for key, system in SYSTEMS.items():
        names = {e.event_id for e in training(system)}
        for c in clauses.CONTRASTS[key]:
            events = {c.event, c.control, c.options.get("later", c.event)}
            assert {f"train_{e}" for e in events} <= names
    rows = [r for s in SYSTEMS.values() for r in describe.contrast_rows(s)]
    text = describe.clause_table(rows)
    assert len(text.splitlines()) == 2 + 10  # ten sentences in nine systems
    for system in SYSTEMS.values():
        assert all(sentence in text for sentence in system.clause_named)
        for claim in consequences.claims(system):
            assert claim.sentence not in text or not claim.withheld


# ---------------------------------------------------------------- truth and controls
@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("key", SYSTEMS)
def test_the_true_system_agrees_with_itself(key, law):
    truth = _truth(key, law)
    rows = clauses.compare(SYSTEMS[key], truth, truth)
    weak = {r["contrast"] for r in rows if r["size"] == "not_scored"}
    expected = {("A7", "changed"): {"right_own"}}
    expected["chemotaxis", "changed"] = {"settling"}  # it adapts imprecisely
    assert weak == expected.get((key, law), set())
    assert all(r["size"] == "match" for r in rows if r["contrast"] not in weak)
    assert all(r["timing"] in ("match", None) for r in rows)
    for found in _labels(key, {r["contrast"]: r for r in rows}).values():
        for name, label in found.items():
            assert label == ("not testable" if name in weak else "agrees")


@pytest.mark.parametrize("key", SYSTEMS)
def test_a_constant_output_passes_nothing(key):
    """Holding still must not count as returning or as a gain."""
    run = trained(key)

    def constant(event, output):
        return np.full(len(run.time), run.output(output, event)[0])

    found = _replay(key, constant)
    assert {r["size"] for r in found.values()} == {"miss"}
    assert {v for x in _labels(key, found).values() for v in x.values()} == {"fails"}


@pytest.mark.parametrize("key", SYSTEMS)
def test_rounding_noise_or_an_invisible_response_passes_nothing(key):
    """A ratio of two tiny readings used to pass without any visible response."""
    run, rng = trained(key), np.random.default_rng(5)

    def noise(event, output):
        y = np.full(len(run.time), run.output(output, event)[0])
        return y + np.r_[0, 1e-12 * rng.standard_normal(len(y) - 1)]

    for _ in range(20):
        assert {r["size"] for r in _replay(key, noise).values()} == {"miss"}

    def faint(event, output):
        rest = run.output(output, "train_zero")
        return rest + 1e-9 * (run.output(output, event) - rest)

    kinds = {c.key: c.measure for c in clauses.CONTRASTS[key]}
    found = _replay(key, faint)
    passed = {k for k, r in found.items() if r["size"] != "miss"}
    assert all(kinds[k] == "first_change" for k in passed)  # a relative change


@pytest.mark.parametrize("key", SYSTEMS)
def test_a_response_in_the_wrong_direction_passes_nothing(key):
    """Every input contrast fails, also when a mirrored swing has both signs."""
    run = trained(key)

    def mirrored(event, output):
        return 2 * run.output(output, "train_zero") - run.output(output, event)

    found = _replay(key, mirrored)
    inputs = [
        c.key for c in clauses.CONTRASTS[key] if not c.event.startswith("initial")
    ]
    assert {found[k]["size"] for k in inputs} <= {"miss"}


def test_the_time_of_a_plateau_does_not_depend_on_rounding():
    """The changed A5 rises within four units and then stays level for fifty."""
    system, run = SYSTEMS["A5"], trained("A5", "changed")
    sd, rng = release.training_sd(system, run), np.random.default_rng(0)
    first = _truth("A5", "changed")[0]["time_since_change"]
    assert first < 5

    def noisy(event, output):
        y = run.output(output, event)
        return y + 1e-10 * sd[output] * rng.uniform(-1, 1, len(y))

    times = {
        clauses.readings(system, noisy, sd)[0]["time_since_change"] for _ in range(20)
    }
    assert times == {first}


def test_a_run_without_a_valid_forecast_is_no_evidence():
    """Its contrasts are unavailable, neither failed nor passed."""
    run = trained("A7")

    def partial(event, output):
        lost = event == "train_initial_output_a"
        return None if lost else run.output(output, event)

    found = _replay("A7", partial)
    labels = _labels("A7", found)
    assert labels[0, "response"] == {"left_own": "unavailable", "right_own": "agrees"}
    assert labels[1, "sign"] == {
        "left_to_right": "unavailable",
        "right_to_left": "agrees",
    }
    stated = clauses.evidence(SYSTEMS["A7"], list(found.values()))
    counts = clauses.tally(found.values(), stated)
    assert counts["checks"]["unavailable"] == 2 and counts["checks"]["fails"] == 0
    assert counts["conditions_with_a_failed_check"] == 0


def test_size_and_timing_are_judged_apart():
    run = trained("chemotaxis")

    def late(event, output):
        y = run.output(output, event)
        return np.r_[np.full(5, y[0]), y[:-5]]

    found = _replay("chemotaxis", late)
    assert (found["drop"]["size"], found["drop"]["timing"]) == ("match", "miss")
    assert found["return"]["size"] == "match"
    labels = _labels("chemotaxis", found)
    assert labels[0, "sign"]["drop"] == "differs"
    assert labels[0, "return"] == {"return": "agrees"}


def test_an_overshoot_of_most_of_the_response_is_not_a_return():
    run = trained("chemotaxis")

    def overshoot(extra):
        def curves(event, output):
            y = run.output(output, event)
            if event != "train_step_100":
                return y
            ramp = np.clip((np.arange(len(y)) - 60) / 400, 0, 1)
            return y + extra * ramp * (y[0] - y.min())

        return _replay("chemotaxis", curves)["return"]

    assert overshoot(0.3)["size"] == "match"
    assert overshoot(0.8)["size"] == "sign_only"
    assert overshoot(0.95)["size"] == "miss"


# --------------------------------------------------- a path is not yet the mechanism
def _model(rhs, hidden):
    """Curves of a small model under the training inputs, with a shared hidden start."""
    system, time = SYSTEMS["A2"], trained("A2").time
    lookup = {e.event_id: e for e in training(system)}
    fake = SimpleNamespace(key="model", rhs=lambda x, u, law: np.array(rhs(*x, u[0])))

    def curves(event, _):
        if event not in ("train_initial_output_a", "train_initial_output_b"):
            return None
        start = initial_state(system, "canonical", lookup[event])[0]
        knots = event_knots(system, lookup[event])
        return solve(fake, "", time, knots, [start, hidden], LOOSE)[0]

    return curves


def test_a_hidden_filter_of_the_input_has_the_path_but_keeps_the_order():
    """The reachability check passes; the training runs contradict the model."""
    edges = {("feed", "h"), ("h", "iodide"), ("iodide", "iodide"), ("feed", "iodide")}
    graph = Graph(frozenset({"iodide", "h"}), frozenset(edges))
    reached = graph.support(frozenset({"iodide"}))
    assert Fact("feed", "iodide", "delayed_path") in reached

    def filtered(y, h, u):
        return [u - y - y**2 - 0.6 * h, 0.8 * u - 0.9 * h]

    def responding(y, h, u):
        return [u - y - 1.5 * y * h, 1.4 * (y - 0.5 * h)]

    assert _replay("A2", _model(filtered, 4.4))["order"]["size"] == "miss"
    found = _replay("A2", _model(responding, 2.0))["order"]
    assert found["replay"] < -0.05  # the hidden quantity responds and pushes back


def test_a_direct_contact_term_changes_the_response_but_not_the_verdict_on_it():
    """The gradual start fails. Whether a bypass exists stays an equation question."""
    system, run = SYSTEMS["A8"], trained("A8")
    lookup = {e.event_id: e for e in training(system)}

    def bypass(x, u, law):
        rate = system.rhs(x, u, law)
        rate[2] += 0.004 * (u[0] - 1.0)
        return rate

    fake = SimpleNamespace(key="bypass", rhs=bypass)
    curves = {}
    for name in ("train_step_p1", "train_zero", "train_late_increase"):
        start = initial_state(system, "canonical", lookup[name])
        knots = event_knots(system, lookup[name])
        curves[name] = solve(fake, "canonical", run.time, knots, start, LOOSE)[2]
    found = _replay("A8", lambda event, _: curves.get(event))
    assert found["stage"]["truth"] > 6.5 and found["stage"]["replay"] < 4
    assert _labels("A8", found) == {
        (0, "scaling"): {"scaling": "fails"},
        (0, "delay"): {"stage": "fails"},
        (0, "exclusive"): {},
        (0, "balance"): {"more": "agrees", "fewer": "agrees"},
    }


def _ramped(rhs, size):
    """First two readings after an input that ramps from 0 to 1 and then stays."""
    x, out = np.zeros(size), []
    for start in (0.0, 1.0):
        x = solve_ivp(
            lambda t, y: rhs(y, min(t, 1.0)),
            (start, start + 1),
            x,
            method="DOP853",
            rtol=1e-12,
            atol=1e-14,
        ).y[:, -1]
        out.append(x[0])
    return clauses.Pair(np.array([0.0, *out]), np.arange(3.0), 1, 3, 1.0)


@pytest.mark.parametrize(
    ("rhs", "size", "bypass", "ratio"),
    [
        (lambda x, u: [u], 1, True, 3.0),
        (lambda x, u: [u**4], 1, True, 6.0),
        (lambda x, u: [x[1], 10 * (u - x[1])], 2, False, 3.4146),
        (lambda x, u: [x[1] + 0.1 * u, u], 2, True, 6.0769),
        (lambda x, u: [x[1], u], 2, False, 7.0),
    ],
)
def test_the_early_ratio_cannot_tell_a_bypass(rhs, size, bypass, ratio):
    """The reviewer's five cases: the limit of 5 is wrong about two of them."""
    value, _ = clauses.early_ratio(_ramped(rhs, size), {"direction": 1})
    assert value == pytest.approx(ratio, abs=1e-4)
    gradual = value > clauses.MEASURES["early_ratio"].limit
    assert (gradual == (not bypass)) == (ratio in (3.0, 7.0))
    kinds = {x.kind: x for x in clauses.CLAUSES["A8"][0].conditions}
    assert not kinds["exclusive"].contrasts  # so no response is ever booked there


def test_an_early_ratio_far_above_the_true_one_does_not_agree():
    """Two hidden stages give 15. A rule without an upper limit accepted that."""
    value, _ = clauses.early_ratio(
        _ramped(lambda x, u: [x[1], x[2], u], 3), {"direction": 1}
    )
    assert value == pytest.approx(15.0, abs=1e-4)
    measure = clauses.MEASURES["early_ratio"]
    assert not measure.limit < value < measure.upper


def test_feedback_can_keep_the_order_of_two_runs():
    """y' = -y - 0.1 z + u, z' = 0.1 y - 3 z: a negative loop without a reversal."""
    t, q = np.linspace(0, 10, 101), np.sqrt(0.99)
    gap = np.exp(-2 * t) * (np.cosh(q * t) + np.sinh(q * t) / q)
    exact = solve_ivp(
        lambda _, x: [-x[0] - 0.1 * x[1], 0.1 * x[0] - 3 * x[1]],
        (0, 10),
        [1.0, 0.0],
        t_eval=t,
        rtol=1e-11,
        atol=1e-14,
    ).y[0]
    assert np.allclose(gap, exact, atol=1e-9) and np.all(gap > 0)
    value, _ = clauses.reversal(clauses.Pair(gap, t, 0, 0, 0.0), {})
    assert value > -clauses.NEGLIGIBLE_SD  # nothing to see, although the loop is there


# ------------------------------------------------------------- three separate findings
def _chemo(curve):
    """A held attractant step in the chemotaxis clock with a given later response."""
    y = np.zeros(601)
    y[60:] = curve(np.arange(541.0))
    return clauses.Pair(y, np.arange(601.0), 60, 601, 100.0)


def test_returning_toward_a_level_is_not_settling_at_it():
    """80% of the drop undone is a return; it never enters the band of 0.05 SD."""
    down = {"direction": -1}
    most = _chemo(lambda t: -1 + 0.8 * (1 - np.exp(-t / 50)))
    assert clauses.returned(most, down)[0] == pytest.approx(0.8, abs=1e-3)
    assert clauses.settled(most, down) == (None, None)
    whole = _chemo(lambda t: -np.exp(-t / 50))
    assert clauses.returned(whole, down)[0] == pytest.approx(1.0, abs=1e-3)
    assert clauses.settled(whole, down)[0] == pytest.approx(150)
    kinds = {x.kind: x.contrasts for x in clauses.CLAUSES["chemotaxis"][0].conditions}
    assert kinds["return"] == ("return",)
    assert clauses.CLAUSES["chemotaxis"][0].beyond_contrasts == ("settling",)


@pytest.mark.parametrize(
    ("back_at", "expected"),
    [
        (540, (None, 600)),  # on the very last sample; this used to count as settled
        (441, (None, 501)),  # 99 further knots inside the band
        (440, (440.0, None)),  # 100 further knots
        (541, (None, None)),  # never
    ],
)
def test_settling_needs_time_to_be_seen(back_at, expected):
    pair = _chemo(lambda t: np.where(t < back_at, -1.0, 0.0))
    assert clauses.settled(pair, {"direction": -1}) == expected


def test_a_reading_that_the_window_cuts_off_is_left_open():
    run = trained("chemotaxis")

    def slow(event, output):
        y = run.output(output, event)
        late = np.where(np.arange(len(y)) < 560, 0.2 * y[0], 0.0)
        return y - late if event == "train_step_100" else y

    found = _replay("chemotaxis", slow)["settling"]
    assert (found["size"], clauses.behaviour(found)) == ("censored", "cut off")


def test_an_output_that_swings_to_the_end_has_not_returned():
    """A junction without damping rings for ever; its late mean is the old voltage."""
    run, system = trained("A3"), SYSTEMS["A3"]
    lookup = {e.event_id: e for e in training(system)}

    def undamped(x, u, law):
        return np.array([x[1], u[0] - 0.3 - 1.579 * x[0]])

    fake, start = SimpleNamespace(key="model", rhs=undamped), {}
    for name in ("train_step_p1", "train_zero"):
        y0 = run.output("voltage", name)[0]
        knots = event_knots(system, lookup[name])
        start[name] = solve(fake, "", run.time, knots, [0.0, y0], LOOSE)[1]
    found = _replay("A3", lambda event, _: start.get(event))["full_return"]
    assert abs(found["replay"]) > 1 and found["size"] == "miss"

    down = {"direction": -1}
    ringing = _chemo(lambda t: np.where(t < 90, -np.exp(-t / 30), np.sin(t / 4)))
    value, _ = clauses.returned(ringing, down)
    assert not 0.5 < value < 1.5


def test_a_nearly_exact_model_agrees_beside_the_limit():
    """A7 with an adaptation rate of 0.095 for 0.1 crosses by 0.0498 for 0.0511 SD."""
    system, run = SYSTEMS["A7"], trained("A7")
    other, lookup = Rivalry(rate=0.095), {e.event_id: e for e in training(system)}
    curves = {}
    for name in ("train_initial_output_b", "train_zero"):
        start = initial_state(system, "canonical", lookup[name])
        knots = event_knots(system, lookup[name])
        states = solve(other, "canonical", run.time, knots, start, LOOSE)
        curves[name] = dict(zip([q.key for q in system.states], states, strict=True))
    found = _replay("A7", lambda e, k: curves[e][k] if e in curves else None)
    assert abs(found["right_own"]["replay"]) < clauses.NEGLIGIBLE_SD
    assert clauses.behaviour(found["right_own"]) == "agrees"


def test_conditions_without_any_evidence_are_counted():
    system = SYSTEMS["A2"]
    found = _replay("A2", lambda event, output: None)
    stated = clauses.evidence(system, list(found.values()))
    counts = clauses.tally(found.values(), stated)
    assert counts["conditions_with_a_failed_check"] == 0
    assert counts["conditions_without_evidence"] == counts["conditions_with_a_check"]
    assert counts["conditions_with_a_check"] == 2
    unread = clauses.evidence(system, [])  # what a half without the pair can say
    assert unread[0]["behaviour"] == {"order": "not read"}


def test_no_finding_is_derived_from_another():
    """A failed check leaves the equations as they were judged, and the reverse."""
    run, system = trained("A6"), SYSTEMS["A6"]

    def misses(event, output):
        rest = run.output(output, "train_zero")
        y = run.output(output, event)
        faster = np.r_[y[0], rest[1:] + (y[1:] - rest[1:]) * 0.96]
        return faster if event == "train_initial_output_a" else y

    compared = list(_replay("A6", misses).values())
    judged = clauses.evidence(system, compared, {1: "present"})
    gain = judged[1]
    assert (gain["kind"], gain["equations"]) == ("gain", "present")
    assert gain["behaviour"] == {"holds_at_first": "fails"} and gain["unresolved"]
    assert judged[0]["equations"] == "not checked"
    words = " ".join(str(r) for r in judged)
    assert "contradicted" not in words and "verdict" not in words
    with pytest.raises(ValueError, match="no stated condition"):
        clauses.evidence(system, compared, {9: "present"})
    with pytest.raises(ValueError, match="is one of"):
        clauses.evidence(system, compared, {1: "proved"})
    with pytest.raises(ValueError, match="belong to another system"):
        clauses.evidence(SYSTEMS["A5"], compared)
    truth = _truth("A6")
    with pytest.raises(ValueError, match="are not those of A6 rise"):
        clauses.compare(system, truth, truth[::-1])


def test_the_two_eyes_and_the_two_directions_stay_apart():
    run = trained("A7")

    def one_eye(event, output):
        y = run.output(output, event)
        if (event, output) != ("train_right_step_p1", "right_percept"):
            return y
        return np.maximum.accumulate(y)  # this eye does not adapt

    labels = _labels("A7", _replay("A7", one_eye))
    assert labels[0, "sign"] == {"left_adapts": "agrees", "right_adapts": "fails"}
    assert labels[1, "sign"] == {"left_to_right": "agrees", "right_to_left": "agrees"}


def test_failed_checks_are_counted_once_per_contrast_and_apart_per_condition():
    """In A4 one missing reversal belongs to two conditions: one failure, not two."""
    run = trained("A4")

    def constant(event, output):
        return np.full(len(run.time), run.output(output, event)[0])

    found = _replay("A4", constant)
    stated = clauses.evidence(SYSTEMS["A4"], list(found.values()))
    counts = clauses.tally(found.values(), stated)
    assert counts["checks"]["fails"] == 1
    assert counts["conditions_with_a_failed_check"] == 2
    assert counts["conditions_with_a_check"] == 2
    everything = Counter()
    for key in SYSTEMS:
        rows = clauses.compare(SYSTEMS[key], _truth(key), _truth(key))
        part = clauses.tally(rows, clauses.evidence(SYSTEMS[key], rows))
        everything += Counter(part["checks"])
        everything["conditions"] += part["conditions_with_a_check"]
    assert everything == {"agrees": 25, "conditions": 18}
