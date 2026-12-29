"""Clause records: what the text states, and three findings that are never merged."""

from collections import Counter
from dataclasses import replace
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.benchmarks.expansion import clauses, consequences, release
from autoformalism.benchmarks.expansion import submission as submissions
from autoformalism.benchmarks.expansion.events import event_knots, training
from autoformalism.benchmarks.expansion.scoring import size_outcome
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
        accuracy=0.0,
    )


def _replay(key, curves, accuracy=clauses.ACCURACY_SD):
    """Outcomes of any set of training curves, by contrast."""
    system = SYSTEMS[key]
    sd = release.training_sd(system, trained(key))
    replay = clauses.readings(system, curves, sd, accuracy=accuracy)
    rows = clauses.compare(system, _truth(key), replay)
    return {r["contrast"]: r for r in rows}


def _labels(key, found):
    """Behaviour of every condition, stated or stronger, by its kind."""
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
    listed = [x for c in records for x in (*c.conditions, *c.stronger)]
    used = [k for x in listed for k in x.contrasts]
    used += [k for c in records for k in c.beyond_contrasts]
    assert sorted(used) == sorted(known)  # each contrast stands in one place
    for c in records:
        assert c.unresolved and c.conditions and c.stronger
        assert bool(c.beyond) == bool(c.beyond_contrasts)
        kinds = [x.kind for x in (*c.conditions, *c.stronger)]
        assert len(set(kinds)) == len(kinds)


def test_a_stated_condition_asks_for_no_more_than_its_sentence():
    """The reviewer's two cases: A2 fixes no direction, A3 excludes no leak."""

    def words(key, standing):
        (clause,) = clauses.CLAUSES[key]
        return {x.kind: x.equations for x in getattr(clause, standing)}

    assert set(words("A2", "conditions")) == {"response", "removal", "identity"}
    assert not any(
        "product of effects" in v for v in words("A2", "conditions").values()
    )
    assert "negative product" in words("A2", "stronger")["negative feedback"]
    assert "a leak is not excluded" in words("A3", "conditions")["accumulation"]
    assert not any("decay" in v for v in words("A3", "conditions").values())
    assert "no decay term" in words("A3", "stronger")["pure integral"]
    assert "voltage" in words("A3", "stronger")["negative feedback"]
    assert "a saturating gain another" in words("A6", "conditions")["gain"]
    assert "plain product" in words("A6", "stronger")["proportional gain"]
    assert (
        "directly or through a hidden"
        in clauses.CLAUSES["A7"][1].conditions[0].equations
    )


def test_a_missing_bypass_is_required_only_where_the_text_says_only():
    """Three clauses used to demand this although their sentence does not."""
    for key, system in SYSTEMS.items():
        for c in clauses.CLAUSES[key]:
            stated = " only " in f" {system.clause_named[c.sentence]} "
            assert stated == any(x.kind == "exclusive" for x in c.conditions)
            assert all(x.kind != "exclusive" for x in c.stronger)


def test_the_table_uses_training_events_and_no_withheld_sentence(tmp_path):
    for key, system in SYSTEMS.items():
        names = {e.event_id for e in training(system)}
        for c in clauses.CONTRASTS[key]:
            events = {c.event, c.control, c.options.get("later", c.event)}
            assert {f"train_{e}" for e in events} <= names
    rows = [r for s in SYSTEMS.values() for r in describe.contrast_rows(s)]
    text = describe.clause_sections(rows)
    assert text.count("\n## ") + 1 == 10  # ten sentences in nine systems
    assert text.count("Stronger reading, not required") == 10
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
    old = {c.key for c in clauses.CONTRASTS[key] if c.old_level}
    assert {r["contrast"] for r in rows if clauses.own_level(r)} == old
    assert all(clauses.own_level(r) in ("", clauses.behaviour(r)) for r in rows)
    weak = {r["contrast"] for r in rows if r["size"] == "not_scored"}
    expected = {("A7", "changed"): {"right_own"}}
    expected["chemotaxis", "changed"] = {"settling"}  # it adapts imprecisely
    assert weak == expected.get((key, law), set())
    assert all(r["size"] == "match" for r in rows if r["contrast"] not in weak)
    assert all(r["timing"] in ("match", None) for r in rows)
    for found in _labels(key, {r["contrast"]: r for r in rows}).values():
        for name, label in found.items():
            contrast = name.removesuffix(clauses.OWN_LEVEL)
            assert label == ("not testable" if contrast in weak else "agrees")


@pytest.mark.parametrize("key", SYSTEMS)
def test_a_constant_output_passes_nothing(key):
    """Holding still must not count as returning or as a gain."""
    run = trained(key)

    def constant(event, output):
        return np.full(len(run.time), run.output(output, event)[0])

    found = _replay(key, constant)
    assert {r["size"] for r in found.values()} == {"miss"}
    labels = {v for x in _labels(key, found).values() for v in x.values()}
    assert labels == (set() if key == "A4" else {"fails"})  # A4: only beyond the text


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
    assert clauses.behaviour(found["drop"]) == "differs"
    labels = _labels("chemotaxis", found)
    assert labels[0, "return"] == {"return": "agrees", "return, own level": "agrees"}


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
    found = _replay("A8", lambda event, _: curves.get(event), accuracy=1e-6)
    assert found["stage"]["truth"] > 6.5 and found["stage"]["replay"] < 4
    assert _labels("A8", found) == {
        (0, "scaling"): {"scaling": "fails"},
        (0, "delay"): {"stage": "fails"},
        (0, "exclusive"): {},
        (0, "depletion"): {"more": "agrees", "fewer": "agrees"},
        (0, "mass action"): {},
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


def test_an_early_ratio_far_above_the_true_one_differs():
    """Two hidden stages in a row give 15: more gradual, but not without a stage."""
    value, _ = clauses.early_ratio(
        _ramped(lambda x, u: [x[1], x[2], u], 3), {"direction": 1}
    )
    assert value == pytest.approx(15.0, abs=1e-4)
    measure = clauses.MEASURES["early_ratio"]
    assert clauses._size(measure, value, 6.7) == "sign_only"
    assert clauses._size(measure, 7.0, 6.7) == "match"
    assert clauses._size(measure, 3.0, 6.7) == "miss"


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
    (clause,) = clauses.CLAUSES["chemotaxis"]
    assert {x.kind: x.contrasts for x in clause.conditions}["return"] == ("return",)
    stronger = {x.kind: x.contrasts for x in clause.stronger}
    assert stronger["complete return"] == ("settling",)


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


@pytest.mark.parametrize(
    ("knot", "size", "label"),
    [
        (503, "censored", "cut off"),  # 443 s: it may still agree with the true 222 s
        (506, "sign_only", "differs"),  # 446 s or later is more than twice as long
        (560, "sign_only", "differs"),
    ],
)
def test_a_reading_that_the_window_cuts_off_is_left_open_only_if_it_is(
    knot, size, label
):
    """The run ends before a return can be seen to last. Its time is a lower limit."""
    run = trained("chemotaxis")

    def slow(event, output):
        y = run.output(output, event)
        k = np.arange(len(y))
        late = np.where((k >= 60) & (k < knot), 0.2 * y[0], 0.0)
        return y - late if event == "train_step_100" else y

    found = _replay("chemotaxis", slow)["settling"]
    assert found["truth"] == 222.0 and found["replay"] is None
    assert (found["size"], clauses.behaviour(found)) == (size, label)
    assert found["own_size"] == size  # the undisturbed run does not move here


def test_an_effect_counts_from_half_of_the_true_one():
    """True effects of 0.053 and 0.051 SD used to fail at 88% of their size."""
    run = trained("A7")
    rest = {k: run.output(k, "train_zero") for k in SYSTEMS["A7"].hard}

    def weaker(share):
        def curves(event, output):
            y = run.output(output, event)
            if not event.startswith("train_initial"):
                return y
            return rest[output] + share * (y - rest[output])

        found = _replay("A7", curves)
        return clauses.behaviour(found["left_own"]), clauses.behaviour(
            found["right_own"]
        )

    assert weaker(0.88) == weaker(0.55) == ("agrees", "agrees")
    assert weaker(0.45) == weaker(0.0) == ("fails", "fails")
    measure = clauses.MEASURES["extreme"]
    for value, size in ((0.4, "match"), (0.3, "sign_only"), (0.04, "miss")):
        assert clauses._size(measure, value, 0.7) == size  # far above the limit
        assert clauses._size(measure, -value, 0.7) == "miss"


def test_a_more_gradual_incubation_differs_and_does_not_fail():
    """Two equal stages with the same mean do what the sentence states."""
    system, run = SYSTEMS["A8"], trained("A8")
    out, lookup = system.hard[0], {e.event_id: e for e in training(system)}

    def staged(x, u, law, n=2, beta=0.45, sigma=0.47, gamma=0.3):
        (s, i), stages = x[:2], x[2:]
        new = u[0] * beta * s * i
        left = [n * sigma * e for e in stages]
        rates = [a - b for a, b in zip([new, *left[:-1]], left, strict=True)]
        return np.array([-new, left[-1] - gamma * i, *rates])

    fake, curves = SimpleNamespace(key="staged", rhs=staged), {}
    first = run.output(out, "train_zero")[0]
    for name in ("train_step_p1", "train_zero", "train_late_increase"):
        knots = event_knots(system, lookup[name])
        start = [0.995, first, 0.001, 0.001]
        curves[name] = solve(fake, "", run.time, knots, start, LOOSE)[1]
    found = _replay("A8", lambda event, _: curves.get(event), accuracy=1e-6)
    assert found["stage"]["replay"] > 9
    assert clauses.behaviour(found["stage"]) == "differs"
    counts = clauses.tally(
        found.values(), clauses.evidence(system, list(found.values()))
    )
    assert counts["conditions_with_a_failed_check"] == 0


def test_a_compensation_that_ends_with_the_attractant_never_overshoots():
    """Desensitization: a = a0 (1 - occ(L) (1 - m)). It compensates and returns."""
    system, run = SYSTEMS["chemotaxis"], trained("chemotaxis")
    lookup, level = {e.event_id: e for e in training(system)}, 0.99999
    first = run.output("kinase_activity", "train_zero")[0]

    def replayed(affinity, on, off):
        def curves(event, _):
            ligand, m = event_knots(system, lookup[event])[0], 0.0
            bound, out = ligand / (ligand + affinity), []
            for i, b in enumerate(bound):
                out.append(first * (1 - b * (1 - m) * level))
                if i + 1 < len(bound):  # the exact step for a constant ligand
                    middle = (b + bound[i + 1]) / 2
                    rate = on * middle + off
                    rest = on * middle / rate
                    m = rest + (m - rest) * np.exp(-rate * (run.time[1] - run.time[0]))
            return np.array(out)

        return _replay("chemotaxis", curves)

    found = replayed(2.0, 0.03, 1e-4)
    assert clauses.behaviour(found["rebound"]) == "fails"
    for k in ("drop", "return"):
        assert clauses.behaviour(found[k]) != "fails"
    system_rows = clauses.evidence(system, list(found.values()))
    counts = clauses.tally(found.values(), system_rows)
    assert counts["conditions_with_a_failed_check"] == 0
    assert counts["stronger_readings_with_a_failed_check"] >= 1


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
    system = SYSTEMS["chemotaxis"]
    found = _replay("chemotaxis", lambda event, output: None)
    stated = clauses.evidence(system, list(found.values()))
    counts = clauses.tally(found.values(), stated)
    for name, size in (("conditions", 1), ("stronger_readings", 2)):
        assert counts[f"{name}_with_a_failed_check"] == 0
        assert counts[f"{name}_with_a_check"] == size
        assert counts[f"{name}_without_evidence"] == size
    unread = clauses.evidence(system, [])  # what a half without the pair can say
    assert unread[0]["behaviour"] == {} and unread[1]["behaviour"] == {
        "return": "not read"
    }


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
    gain, plain = judged[1], judged[3]
    assert (gain["kind"], gain["standing"]) == ("gain", "stated")
    assert gain["equations"] == "present" and gain["behaviour"] == {}
    assert (plain["kind"], plain["standing"]) == ("proportional gain", "stronger")
    assert plain["behaviour"] == {"holds_at_first": "fails"} and plain["unresolved"]
    assert judged[0]["equations"] == plain["equations"] == "not checked"
    words = " ".join(str(r) for r in judged)
    assert "contradicted" not in words and "verdict" not in words
    with pytest.raises(ValueError, match="refers to no condition"):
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
    assert labels[0, "sign"] == {
        "left_adapts": "agrees",
        "left_adapts, own level": "agrees",
        "right_adapts": "fails",
        "right_adapts, own level": "fails",
    }
    assert labels[1, "sign"] == {"left_to_right": "agrees", "right_to_left": "agrees"}


def test_failed_checks_are_counted_once_per_contrast_and_apart_per_condition():
    """A7: six failures in three conditions. A4: one failure that no text asks about."""

    def counted(key):
        run = trained(key)

        def constant(event, output):
            return np.full(len(run.time), run.output(output, event)[0])

        found = _replay(key, constant)
        stated = clauses.evidence(SYSTEMS[key], list(found.values()))
        counts = clauses.tally(found.values(), stated)
        assert (
            counts["conditions_with_a_failed_check"]
            == (counts["conditions_with_a_check"])
        )
        assert counts["stronger_readings_with_a_check"] == 0
        return counts["checks"]["fails"], counts["conditions_with_a_check"]

    assert counted("A7") == (6, 3) and counted("A4") == (1, 0)
    everything, own = Counter(), Counter()
    for key in SYSTEMS:
        rows = clauses.compare(SYSTEMS[key], _truth(key), _truth(key))
        part = clauses.tally(rows, clauses.evidence(SYSTEMS[key], rows))
        everything += Counter(part["checks"])
        own += Counter(part["own_level"])
        everything["stated"] += part["conditions_with_a_check"]
        everything["stronger"] += part["stronger_readings_with_a_check"]
    assert everything == {"agrees": 25, "stated": 8, "stronger": 8}
    assert own == {"agrees": 6}


# ------------------------------------------------------ only checked replays count
def _chemotaxis_replay(change):
    """The true training curves of chemotaxis as a submission, after some change."""
    system, run = SYSTEMS["chemotaxis"], trained("chemotaxis")
    names, output = release.opaque_ids(system), "kinase_activity"
    curves = {e: run.output(output, e).copy() for e in names}
    change(curves)
    starts = {names[e]: {output: run.output(output, e)[0]} for e in names}
    contract = submissions.Contract(
        dict.fromkeys(names.values(), run.time), starts, {output: "positive"}
    )
    events = {
        names[e]: {"time": run.time, "targets": {output: y}} for e, y in curves.items()
    }
    return system, names, submissions.check(contract, events)


def test_a_replay_that_breaks_its_constraint_earns_no_behaviour():
    """Its numbers would agree with every contrast. It is still no evidence."""

    def negative(curves):
        curves["train_step_100"][300] = -0.22

    system, names, found = _chemotaxis_replay(negative)
    sd = release.training_sd(system, trained(system.key))
    assert not found.events[names["train_step_100"]].valid
    assert "kinase_activity" in found.events[names["train_step_100"]].targets
    replay = clauses.replayed(system, found, names, sd, accuracy=0.0)
    rows = {
        r["contrast"]: r for r in clauses.compare(system, _truth(system.key), replay)
    }
    labels = {k: clauses.behaviour(r) for k, r in rows.items()}
    assert labels == {
        "drop": "unavailable",
        "return": "unavailable",
        "settling": "unavailable",
        "rebound": "agrees",
    }
    assert clauses.own_level(rows["return"]) == "unavailable"
    counts = clauses.tally(rows.values(), clauses.evidence(system, list(rows.values())))
    assert counts["checks"]["fails"] == 0 and counts["checks"]["unavailable"] == 3
    raw = {
        names[e]: f.targets for e, f in zip(names, found.events.values(), strict=True)
    }
    with pytest.raises(TypeError, match="check the replay"):
        clauses.replayed(system, raw, names, sd)


def test_a_fallback_says_nothing_about_the_model():
    """The replacement agrees. No table may count that for or against the method."""
    system, names, found = _chemotaxis_replay(lambda curves: None)
    event = names["train_step_100"]
    own = found.events[event]
    failed = replace(own, status="failed", fallback=True)  # as the check says it
    used = submissions.Submission(found.events | {event: failed}, found.problems)
    assert own.valid and used.curve(event, "kinase_activity") is None
    sd = release.training_sd(system, trained(system.key))
    replay = clauses.replayed(system, used, names, sd, accuracy=0.0)
    rows = clauses.compare(system, _truth(system.key), replay)
    assert [clauses.behaviour(r) for r in rows] == [*["unavailable"] * 3, "agrees"]
    counts = clauses.tally(rows, clauses.evidence(system, rows))
    assert counts["conditions_without_evidence"] == 1  # the return
    assert counts["conditions_with_a_failed_check"] == 0


def test_an_output_without_any_spread_has_no_scale():
    run = trained("A2")
    with pytest.raises(ValueError, match="iodide does not vary"):
        clauses.readings(SYSTEMS["A2"], lambda e, k: run.output(k, e), {"iodide": 0.0})


# ------------------------------------------------------------- the run's own old level
def test_a_drifting_control_cannot_make_an_output_return():
    """The reviewer's scalar: y' = -(0.01 + 0.115 u)(y - 3) from 5, u raised at 50.

    The difference to the drifting control is undone to 99%. The run itself falls for
    ever and never comes back to its level before the change.
    """
    t, onset = np.arange(601.0), 50
    held = np.maximum(np.maximum(t - onset, 0) - 0.5, 0)
    control, event = (3 + 2 * np.exp(-0.01 * t - 0.115 * h) for h in (0 * t, held))
    assert np.all(np.diff(event) <= 0)  # it falls until rounding stops it
    pair = clauses.Pair(
        event - control, t, onset + 1, len(t), 1.0, own=event - event[50]
    )
    down = {"direction": -1}
    assert clauses.returned(pair, down)[0] > 0.99
    assert clauses.settled(pair, down)[0] == pytest.approx(318)
    old = replace(pair, difference=pair.own)
    assert clauses.returned(old, down)[0] < 0.01
    assert clauses.settled(old, down) == (None, None)


def test_a_replay_with_a_drifting_control_agrees_only_in_the_difference():
    run = trained("chemotaxis")
    drift = 1.5 * np.clip((run.time - 60) / 400, 0, 1) * 0.1

    def drifting(event, output):
        return run.output(output, event) + drift

    found = _replay("chemotaxis", drifting)
    assert clauses.behaviour(found["return"]) == "agrees"
    assert found["return"]["replay"] == pytest.approx(1.0, abs=1e-5)
    assert found["return"]["own_replay"] > 1.2
    assert clauses.behaviour(found["settling"]) == "agrees"
    assert clauses.own_level(found["settling"]) == "fails"
    labels = _labels("chemotaxis", found)
    assert labels[0, "complete return"] == {
        "settling": "agrees",
        "settling, own level": "fails",
    }
    assert clauses.own_level(found["drop"]) == ""  # says nothing about an old level


# ------------------------------------------------------------- early and tiny readings
def _shrunk(factor):
    """A8 with a response to contacts that is much smaller at first, then the same."""
    run = trained("A8")
    onsets = {"train_step_p1": 80, "train_late_increase": 240}

    def curves(event, output):
        y, rest = run.output(output, event), run.output(output, "train_zero")
        if event not in onsets:
            return y
        size = np.ones(len(y))
        size[: onsets[event] + 2] = factor
        return rest + size * (y - rest)

    return curves


def test_a_ratio_of_two_unresolved_numbers_is_left_open():
    """Two readings of 0.00001 and 0.00007 SD have the right ratio by any accident."""
    tiny = _shrunk(0.02)
    found = _replay("A8", tiny)
    assert found["stage"]["replay"] == pytest.approx(6.6967, abs=1e-3)
    assert clauses.behaviour(found["stage"]) == "indeterminate"
    assert clauses.behaviour(found["scaling"]) == "indeterminate"
    assert clauses.behaviour(found["more"]) == "agrees"  # far above any error
    exact = _replay("A8", tiny, accuracy=1e-9)
    assert clauses.behaviour(exact["stage"]) == "agrees"
    counts = clauses.tally(
        found.values(), clauses.evidence(SYSTEMS["A8"], found.values())
    )
    assert counts["checks"]["indeterminate"] == 2 and counts["checks"]["fails"] == 0
    assert counts["conditions_without_evidence"] == 2


def test_the_exact_curves_leave_two_early_readings_open():
    """The true differences in A8 are as small as the error that is assumed."""
    seen = Counter()
    for key in SYSTEMS:
        run = trained(key)
        found = _replay(key, lambda event, output, run=run: run.output(output, event))
        seen += Counter(clauses.behaviour(r) for r in found.values())
        for k, r in found.items():
            still_open = (key, k) in {("A8", "stage"), ("A8", "scaling")}
            assert (clauses.behaviour(r) == "indeterminate") == still_open
    assert seen == {"agrees": 23, "indeterminate": 2}


def _larger_at_first(first):
    """A8 with an extra response that sets in like one slow stage and then fades."""
    run = trained("A8")
    sd = release.training_sd(SYSTEMS["A8"], run)["infectious_fraction"]
    onsets = {"train_step_p1": (80, first), "train_late_increase": (240, 1.6 * first)}

    def curves(event, output):
        y = run.output(output, event).copy()
        if event in onsets:
            onset, size = onsets[event]
            k = np.maximum(np.arange(len(y)) - onset + 1.0, 0)
            rise = np.where(k > 1, k**3 - np.maximum(k - 1, 0) ** 3, np.minimum(k, 1))
            y += sd * size * rise * np.exp(-np.maximum(k - 2, 0) / 4)
        return y

    return curves


def test_a_wrong_early_size_earns_no_agreement_that_the_exact_curves_cannot_have():
    """A response 20 times too large has a clear ratio, and it is the right one.

    It used to agree with 25 of 25 contrasts, against 23 for the exact curves.
    """
    curves = _larger_at_first(0.012)
    found = _replay("A8", curves)
    assert 5 < found["stage"]["replay_lowest"] < found["stage"]["replay_highest"] < 9
    for k in ("stage", "scaling"):
        assert clauses.behaviour(found[k]) == "indeterminate"
        assert clauses.behaviour(_replay("A8", curves, accuracy=1e-6)[k]) == "agrees"
    exact = _truth("A8")
    needed = {r["contrast"]: r["tolerated_error"] for r in exact}
    assert needed["more"] is needed["fewer"] is None
    for k, per_curve in (("stage", 6.7e-5), ("scaling", 3.6e-4)):
        assert needed[k] / 2 == pytest.approx(per_curve, rel=0.02)
        run = trained("A8")
        for factor, label in ((0.98, "agrees"), (1.02, "indeterminate")):
            again = _replay(
                "A8",
                lambda e, o, r=run: r.output(o, e),
                accuracy=factor * needed[k] / 2,
            )
            assert clauses.behaviour(again[k]) == label
    assert _truth("A6")[1]["tolerated_error"] / 2 == pytest.approx(0.0052, rel=0.02)


def test_a_clear_early_failure_stays_a_failure():
    """The saved full fit starts with -0.043 and -0.030 SD: the wrong sign, resolved."""
    run, sd = trained("A8"), release.training_sd(SYSTEMS["A8"], trained("A8"))

    def wrong(event, output):
        y = run.output(output, event).copy()
        onset = {"train_step_p1": 80, "train_late_increase": 240}.get(event)
        if onset:
            rest = run.output(output, "train_zero")[onset : onset + 2]
            y[onset : onset + 2] = rest + np.array([-0.04326, -0.02998]) * sd[output]
        return y

    found = _replay("A8", wrong)
    for k in ("stage", "scaling"):
        assert found[k]["replay"] is None and clauses.behaviour(found[k]) == "fails"


@pytest.mark.parametrize("name", ["early_ratio", "first_change", "effect_growth"])
def test_a_label_of_an_early_reading_holds_for_every_error(name):
    """Random pairs and random errors within the bound never change a given label."""
    rng, seen = np.random.default_rng(11), Counter()
    measure, t = clauses.MEASURES[name], np.arange(60.0)
    truth = {"early_ratio": 6.7, "first_change": -0.0044, "effect_growth": 1.0}[name]
    option = {"direction": 1}
    row = {"value": truth, "time_since_change": None, "tolerated_error": None}

    def label(pair):
        value, _ = measure.read(pair, option)
        spread = measure.spread(pair, option)
        replay = {
            "value": value,
            "cut_off": False,
            "time_since_change": None,
            "lowest": spread[0] if spread else None,
            "highest": spread[1] if spread else None,
            "may_have_no_value": spread[2] if spread else True,
            "assumed_error": pair.error,
        }
        return clauses._judged(measure, row, replay, 1.0)[0]

    def pair(first, second, tail, error):
        y = np.zeros(60)
        y[5], y[6], y[7:] = first, second, tail
        if name == "first_change":
            y[0], y[1], y[2:] = first, second, tail
        return clauses.Pair(y, t, 5, 60, 0.5, error=error)

    def draw():
        size = 10 ** rng.uniform(-4, -1)
        tail = rng.choice([0.049, 0.0505, 0.2])
        if name == "first_change":  # a start of any size that hardly changes at first
            return size, size * (1 + rng.choice([0.0, 0.015, 0.025, 0.1])), tail
        second = size * 9 * rng.uniform(0.95, 1.05) * rng.choice([1, 0.5, -1])
        return size * rng.choice([1, 1, 1, -1]), second, tail

    for _ in range(3000):
        error, one, two = 10 ** rng.uniform(-5, -1.5), draw(), draw()
        base = pair(*one, error)
        if name == "effect_growth":
            base = replace(base, later=pair(*two, error))
        found = label(base)
        seen[found] += 1
        if found == "undecided":
            continue
        for _ in range(4):
            off = rng.uniform(-error, error, 60)
            if name == "first_change":
                off[0] = 0.0  # the start is given
            moved = replace(base, difference=base.difference + off, error=0.0)
            if base.later is not None:
                other = base.later.difference + rng.uniform(-error, error, 60)
                later = replace(base.later, difference=other, error=0.0)
                moved = replace(moved, later=later)
            assert label(moved) == found
    assert seen["match"] > 50 and seen["undecided"] > 50 and seen["miss"] > 50


def test_the_early_readings_say_how_small_they_are():
    for key in SYSTEMS:
        rows = _truth(key)
        for c, r in zip(clauses.CONTRASTS[key], rows, strict=True):
            early = c.measure in ("early_ratio", "first_change", "effect_growth")
            assert (r["finest_difference"] is not None) == early
            if early:  # below one sample of 1% noise, which scatters by 0.01 SD
                assert r["finest_difference"] < 0.01
                assert r["lowest"] == pytest.approx(r["value"]) == r["highest"]


# ------------------------------------------------- what growth and order do not show
def _driven(rhs, start, onset, height, horizon=150.0, h=0.25):
    """A run whose input rises from 1 by ``height`` just before an onset."""
    corners = [0.0, onset - h, onset, horizon]
    t, x, out = np.arange(0, horizon + h / 2, h), np.array(start, float), [start]
    for a, b in pairwise(corners):
        inside = t[(t > a + 1e-9) & (t <= b + 1e-9)]

        def u(s):
            return 1 + height * min(max((s - onset + h) / h, 0.0), 1.0)

        found = solve_ivp(
            lambda s, y: rhs(y, u(s)), (a, b), x, t_eval=inside, rtol=1e-11, atol=1e-14
        )
        out += list(found.y.T)
        x = found.y[:, -1]
    return t, np.array(out)[:, -1]


def _growth(rhs, start, sd):
    pairs = []
    for onset, height in ((20.0, 0.5), (60.0, 0.4)):  # as in A8
        (t, event), (_, rest) = (_driven(rhs, start, onset, v) for v in (height, 0.0))
        pairs.append(
            clauses.Pair((event - rest) / sd, t, int(onset * 4), len(t), height)
        )
    pair = replace(pairs[0], later=pairs[1])
    return clauses.effect_growth(pair, {"direction": 1})[0]


def test_a_growing_effect_does_not_show_that_an_input_multiplies():
    """The reviewer's case: the input adds to a rate, and its first effect doubles.

    x' = -0.07 x and y' = 0.1 (u - 1) - (0.1 + x)(y - 0.1). The background slows the
    decay of y. Without it the system is linear and time-invariant, and nothing grows.
    """

    def additive(y, u):
        return [-0.07 * y[0], 0.1 * (u - 1) - (0.1 + y[0]) * (y[1] - 0.1)]

    def invariant(y, u):
        return [0.0, 0.1 * (u - 1) - 0.1 * (y[1] - 0.1)]

    truth = _truth("A8")[1]["value"]
    found = _growth(additive, [20.0, 0.1], 0.02)
    assert found == pytest.approx(1.0724, abs=1e-3) and truth == pytest.approx(
        1.0044, abs=1e-3
    )
    assert size_outcome(found, truth, 0.1, False) == "match"
    assert _growth(invariant, [0.0, 0.1], 0.02) == pytest.approx(0.0, abs=1e-6)
    shows = {c.key: c.shows for c in clauses.CONTRASTS["A8"]}["scaling"]
    assert "zero" not in shows and "cannot show" in shows


def test_a_consumption_that_only_grows_never_reverses_the_order_of_a4():
    """Two usual forms do all that the sentence says and still fail this contrast.

    More nutrient means more consumption, less oxygen, less consumption later and so
    more nutrient: a positive loop. The true system reverses, because its consumption
    falls at high nutrient. The contrast is therefore no check of a stated condition.
    """
    truth = {r["contrast"]: r for r in _truth("A4")}["order"]
    assert truth["value"] < -clauses.NEGLIGIBLE_SD
    (clause,) = clauses.CLAUSES["A4"]
    rng, t = np.random.default_rng(3), np.linspace(0, 60, 601)
    assert not any(x.contrasts for x in (*clause.conditions, *clause.stronger))
    assert clause.beyond_contrasts == ("order",)

    def gap(uptake, supply, back, share, slow):
        def rhs(_, x):
            flux = uptake(x[0]) * x[1]
            return [supply - flux, slow * (back * (1 - x[1]) - share * flux)]

        runs = [
            solve_ivp(rhs, (0, 60), [n, 0.6], t_eval=t, rtol=1e-9, atol=1e-12).y[0]
            for n in (3.0, 1.0)
        ]
        return runs[0] - runs[1]

    for _ in range(20):
        k, half = rng.uniform(0.2, 2), rng.uniform(0.2, 3)
        rest = rng.uniform(0.05, 1), *rng.uniform(0.1, 2, 2), rng.uniform(0.05, 1)
        for uptake in (lambda n, k=k: k * n, lambda n, k=k, h=half: k * n / (h + n)):
            assert gap(uptake, *rest).min() > -1e-7


def test_positive_loops_keep_the_order_and_changing_signs_do_not():
    """Kamke: a reversal also excludes monotone models with responding hidden states."""
    rng, t = np.random.default_rng(4), np.linspace(0, 12, 241)

    def gap(rhs, size):
        runs = [
            solve_ivp(
                rhs, (0, 12), [y0, *[0.3] * size], t_eval=t, rtol=1e-9, atol=1e-12
            )
            for y0 in (1.0, 0.4)
        ]
        return (runs[0].y[0] - runs[1].y[0]) / 0.6

    for _ in range(25):
        n = int(rng.integers(2, 5))
        sign = np.r_[1, rng.choice([-1, 1], n - 1)]  # flips some hidden states
        a = rng.uniform(0, 1.5, (n, n)) * np.outer(sign, sign)
        np.fill_diagonal(a, -rng.uniform(1.0, 4.0, n))

        def positive(s, x, a=a):  # tanh keeps every sign and every loop
            leak = np.diag(np.diag(a))
            return (a - leak) @ np.tanh(x) + leak @ x + 0.5 * np.sin(s)

        assert gap(positive, n - 1).min() > -1e-7

    def turning(s, x):
        """No negative product at any time, but both signs flip at s = 1."""
        side = 1.0 if s < 1 else -1.0
        return [-0.5 * x[0] + 3 * side * x[1], -0.1 * x[1] + 3 * side * x[0]]

    assert gap(turning, 1).min() < -clauses.NEGLIGIBLE_SD
