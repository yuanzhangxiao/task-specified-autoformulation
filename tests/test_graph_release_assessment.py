"""Independent evidence must not condition the prediction bank on B."""

from copy import deepcopy

import numpy as np

from scripts.graph_release import assessment, language, locks
from tests.test_graph_release_construct import PROMPT, records


def assess(rows, suffix="u must affect y."):
    c = language.interpret(PROMPT + " Gaussian SD for y = 0.01. " + suffix, rows)
    return locks.plain(assessment.diagnose(c, rows))


def test_challenge_a_prohibition_not_the_whole_output():
    r = assess(records(), "u cannot influence y.")
    assert set(r["proposal_ids"]).isdisjoint(r["assessment_ids"])
    stats = r["targets"]["y"]
    claim = stats["statements"]["joint"]
    assert claim["posterior_named"] < 1e-8
    assert claim["log_bayes_factor"] < -40
    assert claim["disposition"] == "challenge_within_roster"
    assert stats["posterior_outside"] < 1e-6


def test_nonidentical_hypotheses_can_have_identical_trajectories():
    r = assess(records(same=True))
    claim = r["targets"]["y"]["statements"]["required_1"]
    assert 0.15 < claim["posterior_named"] < 0.85
    assert claim["disposition"] == "unresolved"


def test_selection_does_not_see_assessment_or_enforce_scientific_claim():
    r = records()
    version = assess(r)["targets"]["y"]
    alt = deepcopy(r)
    for row in assessment.split(alt)[1]:
        row["targets"]["y"][1:] = [15.0, -3.0] * 8
    other = assess(alt, "u cannot influence y.")["targets"]["y"]
    for key in ("prior_gain_sd", "settings_A", "menu", "support_count"):
        assert version[key] == other[key]
    assert other["posterior_outside"] > 0.999999
    assert other["excluded"] == other["support_count"]
    assert other["statements"]["joint"]["disposition"] == "inadequate_roster"
    assert version["excluded"] < version["support_count"]


def test_missing_noise_and_small_design_are_explicit():
    r = records()
    assert assessment.diagnose(language.interpret(PROMPT, r), r) == {
        "status": "no_specified_noise_law"
    }
    assert assess(r[:2])["status"] == "too_few_events_for_split"


def test_reserve_score_restarts_and_is_invariant_to_order():
    a = np.arange(8, dtype=float)
    assert np.isclose(
        assessment._outside(a, np.array([0, 3])),
        assessment._outside(np.r_[a[3:], a[:3]], np.array([0, 5])),
    )


def test_do_not_condition_on_measured_downstream_series():
    rows = records(targets=2)
    c = language.interpret(
        "Predict y and a. Use measured initial conditions. "
        "a must affect y. Gaussian SD for y = 0.01. Gaussian SD for a = 0.01.",
        rows,
    )
    result = assessment.diagnose(c, rows)
    assert result["deferred"] == {"y": "coupled_gain_law"}
    assert set(result["targets"]) == {"a"}
