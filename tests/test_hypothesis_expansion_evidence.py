"""Agreement with old comparisons and new ambiguity cases."""

import pytest

from scripts.hypothesis_expansion import certificate as cert
from scripts.hypothesis_expansion import evidence as ev
from scripts.latent_predictions import challenge_score, signatures
from scripts.latent_predictions import measurement as m
from tests.test_latent_predictions_measurement import events


def test_all_old_disjoint_sets_select_identically_and_count_exactly_one_side():
    assert len(set(ev.all_original())) == 25
    menu = m.Menu(events(), 1, ["launch"])
    context = (menu, "output", 2)
    models = {
        k: {
            "fitted": {
                "curves": [{"output": [i + 2.0] * len(e["time"])} for e in events()],
                "gap": 1e-10,
                "warnings": [],
            }
        }
        for i, k in enumerate(signatures.OPERATORS)
    }
    features = ev.features(context, models)
    data = [
        {"trajectory_id": str(i), "targets": {"y": [2.01] * len(e["time"])}}
        for i, e in enumerate(events())
    ]
    for tag in ev.all_original():
        assert ev.parse(tag) == signatures.parse_key(tag)
        exp = signatures.select(menu, features, 2, tag)
        assert exp == ev.test_choice(context, features, tag)
        assert ev.observe(
            context, tag, exp, models, data, "y"
        ) == challenge_score.scores(context, tag, exp, models, data, "y")
    mixed = "law_a|single"
    assert ev.test_choice(context, features, mixed)["issue"] == "simulation"
    models["law_a"] = models["serial"]
    choice = ev.test_choice(context, ev.features(context, models), mixed)
    assert ev.observe(context, mixed, choice, models, data, "y")["match"] == "right"


def test_unknowns_and_incompatible_answers_are_counted_separately():
    old = {k: signatures.signature(k) for k in signatures.OPERATORS}
    first = old["single"]
    second = old["serial"]
    pair = {"A": first, "B": second}
    assert ev.classify(pair, old) == signatures.classify(
        {"status": "valid", "pair": pair}
    )
    assert ev.compare(first, second)
    new = second | {"after": "declining", "doubling": cert.MORE}
    assert ev.classify(pair | {"B": new}, old)["status"] == "outside"
    assert ev.classify(pair | {"B": new}, old | {"law": new})["status"] == "distinct"
    a = first | {"onset": "unknown", "doubling": "unknown"}
    b = second | {"after": "unknown", "doubling": "unknown"}
    assert not ev.compare(a, b)
    assert ev.classify({"A": a, "B": b}, old)["status"] == "distinct"
    assert ev.classify({"A": a, "B": b}, old | {"law": new})["status"] == "overlap"
    assert ev.classify({"B": first}, old)["status"] == "incomplete"
    with pytest.raises(ValueError):
        ev.parse("single|single")


def test_training_tie_goes_to_old_unwarned_fit():
    metrics = {
        "single": {"nmse": 0.02, "warnings": []},
        "law": {"nmse": 0.02 - 1e-14, "warnings": []},
        "serial": {"nmse": 0.001, "warnings": ["x"]},
        "other": {"nmse": None, "warnings": []},
    }
    assert ev.choose(metrics, list(metrics)) == "single"
    assert ev.choose(metrics, ["serial", "other"]) is None
    metrics["law"]["nmse"] -= 1e-6
    assert ev.choose(metrics, list(metrics)) == "law"
