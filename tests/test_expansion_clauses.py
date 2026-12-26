"""Clause records: only what the text states, and contrasts that can contradict."""

from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.benchmarks.expansion import clauses, consequences, release
from autoformalism.benchmarks.expansion.events import event_knots, training
from autoformalism.benchmarks.expansion.simulate import initial_state, solve
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS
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
        assert all(x.contrasts for x in c.conditions if x.kind != "identity")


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
    for v in clauses.verdicts(SYSTEMS[key], rows):
        expected = "not testable" if v["kind"] == "identity" else "not contradicted"
        assert v["verdict"] == expected


@pytest.mark.parametrize("key", SYSTEMS)
def test_a_constant_output_passes_nothing(key):
    """Holding still must not count as returning or as a gain."""
    run = trained(key)

    def constant(event, output):
        return np.full(len(run.time), run.output(output, event)[0])

    found = _replay(key, constant)
    assert {r["size"] for r in found.values()} == {"miss"}
    verdicts = clauses.verdicts(SYSTEMS[key], list(found.values()))
    assert {v["verdict"] for v in verdicts} <= {"contradicted", "not testable"}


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


def test_a_run_without_a_valid_forecast_fails_its_contrasts_only():
    run = trained("A7")

    def partial(event, output):
        lost = event == "train_initial_output_a"
        return None if lost else run.output(output, event)

    found = {k: r["size"] for k, r in _replay("A7", partial).items()}
    assert found["left_own"] == found["left_to_right"] == "failure"
    assert found["right_to_left"] == found["left_adapts"] == "match"


def test_size_and_timing_are_judged_apart():
    run = trained("chemotaxis")

    def late(event, output):
        y = run.output(output, event)
        return np.r_[np.full(5, y[0]), y[:-5]]

    found = _replay("chemotaxis", late)
    assert (found["drop"]["size"], found["drop"]["timing"]) == ("match", "miss")
    assert found["return"]["size"] == "match"
    first, second = clauses.verdicts(SYSTEMS["chemotaxis"], list(found.values()))
    assert first["verdict"] == "direction only"
    assert second["verdict"] == "not contradicted"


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


def test_a_direct_contact_term_shows_in_the_first_two_readings():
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
    assert found["stage"]["size"] == found["scaling"]["size"] == "miss"
    assert found["more"]["size"] == found["fewer"]["size"] == "match"
    verdict = {
        v["kind"]: v["verdict"] for v in clauses.verdicts(system, list(found.values()))
    }
    assert verdict["exclusive"] == "contradicted"
    assert verdict["balance"] == "not contradicted"
