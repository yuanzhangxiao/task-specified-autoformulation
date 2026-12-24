"""Observable contrasts use public inputs and separately fitted trajectories."""

from collections import Counter
from dataclasses import asdict
from itertools import product

import pytest

from scripts.latent_predictions import measurement as m
from scripts.latent_predictions import selection as choose


def setup():
    events = [{"time": [0, 1, 2, 3, 4], "inputs": {"u": [0, 1, 0, 0, 0], "v": [1] * 5}}]
    menu = m.Menu(events, 1, ["u", "v"])
    a = {"curves": [{"a": [0, 1, 0, 3, 1]}], "warnings": [], "gap": 1e-10}
    b = a | {"curves": [{"a": [0, 0, -1, 1, 1]}]}
    return menu, m.field(menu, "a", 1.0, a, b)


def nomination(**kw):
    answer = {
        "wave": "step",
        "read_at": "half",
        "amplitude": "one",
        "input": "u",
        "event": "largest_peak",
        "window": "early",
        "statistic": "mean",
        "isolated": "A_higher",
        "field": "A_higher",
    } | kw
    return {"status": "valid", "answer": answer, "side": 0}


def test_prediction_success_does_not_depend_on_naming_or_order():
    a = nomination()
    b = nomination(isolated="B_higher", field="B_higher") | {"side": 1}
    first = choose.controlled(a, "serial", 1)
    assert first == choose.controlled(b, "serial", 1)
    assert first["verdict"] == "correct"
    assert choose.controlled(a, "serial", -1)["verdict"] == "incorrect"
    assert (
        choose.controlled(nomination(read_at="two"), "serial", 1)["verdict"]
        == "incorrect"
    )
    assert (
        choose.controlled(nomination(isolated="same"), "rescaled", -1)["verdict"]
        == "equality"
    )
    assert (
        choose.controlled(nomination(isolated="undetermined"), "serial", -1)["verdict"]
        == "abstain"
    )
    assert choose.verdict("same", "same") == "unresolved"
    with pytest.raises(ArithmeticError):
        choose.verdict("same", "rival", True)


def test_independent_disagreement_is_verified_before_a_claim_can_advance():
    menu, field = setup()
    noms = [
        nomination(),
        nomination(window="middle", statistic="maximum", field="B_higher"),
        nomination(input="v"),
        nomination(window="tail"),
        {"status": "invalid"},
        {"status": "truncated"},
    ]
    rated = [choose.controlled(r, "serial", 1) for r in noms]
    result = choose.candidate(menu, field, rated, "serial")
    assert [r["verdict"] for r in result["trials"]] == [
        "correct",
        "incorrect",
        "constant_input",
        "short_followup",
        "invalid",
        "truncated",
    ]
    assert result["verified"]["gap"] == 1
    assert result["measurement_only"]["gap"] == 2
    no = choose.candidate(menu, field, [rated[1]], "serial")
    assert no["verified"]["issue"] == "no_test"
    assert no["measurement_only"]["gap"] == 2
    assert (
        choose.candidate(menu, field, [rated[0] | {"verdict": "incorrect"}], "serial")[
            "verified"
        ]["issue"]
        == "no_test"
    )


def test_four_design_control_matches_exhaustive_sampling_including_exact_ties():
    menu, field = setup()
    ordered = list(menu.index)
    assert len(ordered) == 6
    expected = Counter()
    for draws in product(ordered, repeat=4):
        picked = m.pick(menu, field, [menu.index[w] for w in draws])
        expected[picked] += 1 / len(ordered) ** 4
    computed = choose.probabilities(menu, field, 4)
    assert sum(r["probability"] for r in computed) == pytest.approx(1)
    for t, weight in expected.items():
        (r,) = [v for v in computed if v["test"] == asdict(t)]
        assert r["probability"] == pytest.approx(weight)
    for x in choose.probabilities(menu, field, 1):
        assert x["probability"] == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        choose.probabilities(menu, field, 0)
    identical = {w: r | {"actual": "same", "gap": 0} for w, r in field.items()}
    assert choose.probabilities(menu, identical, 4) == [
        {"probability": 1.0, "test": None}
    ]
    with pytest.raises(ValueError):
        choose.decide({}, {"split": "val"}, {}, {}, {}, {})
    with pytest.raises(ValueError):
        choose.validate({"packet": []}, {"route": {"alt": "packet"}})


def test_nearby_grid_detects_a_counterexample_but_preserves_equivalent_coordinates():
    from scripts.latent_predictions import dynamics, nearby

    assert len(nearby.grid([0.0, 0.0])) == 33
    assert len(nearby.grid([dynamics.LIMIT, -dynamics.LIMIT])) == 13
    with pytest.raises(ValueError):
        nearby.grid([1e6, 0])

    def point(v, loss):
        return {"values": [v], "gap": 0.0, "params": [0, 0], "nmse": loss}

    panel = {
        "windows": [{"location": "W"}],
        "single": [point(1, 0.01), point(3, 0.0101), point(100, 0.02), point(-1, None)],
        "serial": [point(2, 0.01)],
    }
    bound = nearby.bounds(panel, panel["windows"][0], "serial", 2.0)
    assert bound["counts"] == [2, 1] and bound["reversed"]
    assert bound["low"]["signed_gap"] == -0.5 and bound["high"]["signed_gap"] == 0.5
    control = nearby.bounds(panel, panel["windows"][0], "rescaled", 2.0)
    assert not control["reversed"] and control["directions"] == ["same"]


def test_exact_worst_case_matches_enumeration_for_both_signs():
    from scripts.latent_predictions import robust

    def points(v, loss=0.03):
        return [{"values": [x], "gap": 1e-12, "nmse": loss} for x in v]

    for u, v in (([1, 2], [0, -1]), ([-2, 1], [0, 4]), ([1, 2], [7, 9])):
        r = robust.separation(points(u), points(v), 0, 3.0)
        diffs = [(a - b) / 3 for a, b in product(u, v)]
        assert r["low"] == min(diffs) and r["high"] == max(diffs)
        assert r["margin"] == max(0, min(diffs), -max(diffs))
    case = {"single": points([1, 2]), "serial": points([0, 1], 0.05)}
    assert list(map(len, robust.band_members(case, "serial", False))) == [2, 2]
    assert list(map(len, robust.band_members(case, "serial", True))) == [2, 0]


def test_stable_design_can_differ_from_the_largest_fitted_gap():
    from scripts.latent_predictions import robust

    menu, tests = setup()
    old = m.result(menu, m.pick(menu, tests, menu.entries), tests)
    loc = m.Window(**old["location"])

    def center(key):
        return {"values": [tests[w][key] for w in menu.index], "gap": 0.0, "nmse": 0.01}

    v = center("single")
    v["values"][list(menu.index).index(loc)] = -100.0
    panel = {
        "windows": [asdict(w) for w in menu.index],
        "single": [center("single"), v],
        "serial": [center("rival")],
    }
    stats = robust.diagnostics(menu, panel, "serial", 1.0)
    old_request = m.Test(**old["test"])
    decision = robust.decide(menu, tests, stats, old, menu.entries)
    assert decision["original"]["local"]["reversed"]
    assert decision["protected"]["local"]["margin"] > 0
    assert decision["original"]["location"] != decision["protected"]["location"]
    limited = robust.decide(menu, tests, stats, old, [old_request])
    assert limited["protected"]["issue"] == "no_test"
    with pytest.raises(ValueError, match="distinct"):
        robust.diagnostics(menu, panel, "rescaled", 1.0)
