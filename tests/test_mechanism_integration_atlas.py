"""Never connect a development score or sensor name to a different fit."""

from copy import deepcopy

import pytest

from scripts.mechanism_integration import atlas


def test_summary_distinguishes_support_and_endorsement():
    card = {
        "initial_starts": 2,
        "strategies": {
            "revision": {
                "additional_starts": 3,
                "forecast": {
                    "status": "supported",
                    "supported_reading": False,
                    "training_nmse": 0.25,
                },
            }
        },
    }
    question = {
        "cards": {"test": card},
        "validation": [{"models": {"test/revision": {"nmse": 2.0}}}],
    }
    other = deepcopy(question)
    other["cards"]["test"]["strategies"]["revision"]["forecast"][
        "supported_reading"
    ] = True
    other["validation"] = [{"models": {"test/revision": {"nmse": 1.0}}}] * 2
    z = atlas.summary({"x": question, "y": other})["test/revision"]
    assert z == {
        "initial": 4,
        "starts": 6,
        "count": 2,
        "median": 1.5,
        "mean": 1.5,
        "train": 0.25,
        "pass": 2,
        "endorsed": 1,
    }


def test_pairing():
    cards = {"m": {"strategies": {"revision": {"digest": "model"}}}}
    score = {
        "nmse": 0.02,
        "raw_nmse": 0.02,
        "per_output": {"v": 0.02},
        "status": "valid",
        "fallback": False,
        "outside": {},
    }
    m = {"fit": "fit-model", "predicted": {"v": [1, 2]}, "score": score}
    v = {
        "key": {
            "observed": {"v": [1, 2.2]},
            "event": "a",
            "schedule": {"time": [0, 1]},
            "models": {"m/revision": m},
        }
    }
    assert atlas.curves(v, cards)[0]["models"]["m/revision"]["nmse"] == 0.02
    score["fallback"] = True
    with pytest.raises(ValueError, match="unpaired"):
        atlas.curves(v, cards)
    score["fallback"] = False
    m["fit"] = "fit-replaced"
    with pytest.raises(ValueError, match="unpaired"):
        atlas.curves(v, cards)


def test_no_role_substitution():
    # A conflict between multiple readings forbids assignment even if another
    # coordinate would predict the sensor without error.
    state = {
        "role": {"status": "no_coordinate"},
        "all": {"status": "estimated", "nmse": 0},
        "role_contrast": {"status": "no_coordinate"},
    }
    p = {
        "references": {"y": {"links": [{"citation": "L3"}]}},
        "mapping": {"revision": {"forecast": "v"}},
        "models": {"v": {"primary": {"sensors": {"y": state}}}},
    }
    assert atlas.measurement(p, {}, "y") == {"status": "no_coordinate", "linked": True}
