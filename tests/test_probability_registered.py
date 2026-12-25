"""Verify preregistration, posterior odds and the ordered safety test."""

import copy
import json
import math

import numpy as np
import pytest

from scripts.probabilistic_assessment import registered, sequential
from scripts.probabilistic_assessment.posterior import Prior
from scripts.probability_challenge import systems
from tests.test_constructed_apply import example

PRIOR = Prior((0.1, 0.6, 0.3), 1.0, 0.5)


def test_probabilities_are_distinct_from_evidence_thresholds():
    def rule(x, z, prior=PRIOR):
        return sequential.update(
            prior, 0.025, (math.log(x), 0.0), [0.0, math.log(z)], (1, 1), (2, 3)
        )

    # E against N is x * (2/3 + z/3). No-history rejection also needs this.
    base = rule(1, 50)
    assert base["depth"] == 0
    assert base["class_probabilities"]["history"] > 0.95
    assert math.exp(base["log_e_against_none"]) == pytest.approx(52 / 3)
    assert rule(50, 1)["depth"] == 1
    assert rule(4, 50)["depth"] == 2
    assert rule(1, 1)["class_probabilities"]["none"] == pytest.approx(0.1)
    p = Prior((0.9997, 0.0002, 0.0001), 1.0, 0.5)
    assert rule(50, 1, p)["depth"] == 1
    assert rule(50, 1, p)["class_probabilities"]["effect"] < 0.02


def test_unsupported_or_numerically_unavailable():
    args = PRIOR, 0.025
    r = sequential.update(*args, (0, 0), [None, None], (0, 0), (0, 0))
    assert (
        r["reason"] == "no_matched_change"
        and r["class_probabilities"]["effect"] is None
    )
    r = sequential.update(*args, (30, 0), [None, None], (2, 0), (0, 0))
    assert r["depth"] == 1 and r["class_probabilities"]["history"] is None
    assert sequential.update(*args, None, [0.0, 1.0], (1, 1), (1, 1))["depth"] == 0
    with pytest.raises(ValueError):
        sequential.update(*args, (1.0, 0.0), [0.0, 1.0], (0, 0), (1, 1))
    with pytest.raises(ValueError):
        sequential.update(*args, (0.0, 0.0), [0.0, np.nan], (1, 1), (1, 1))


def _write(path, payload):
    path.write_text(json.dumps(payload))
    return path


@pytest.mark.parametrize("regime", ["pulse", "step", "tied"])
def test_external_registration_and_enforced_boundaries(tmp_path, regime):
    d = example()
    source = list(systems.block(821, "rotation", regime))[2]
    packet = copy.deepcopy(source.public)
    d["experiment"] = packet
    d["background"] = ""
    d["prior"] = {
        "masses": list(PRIOR.masses),
        "scale": packet["sd"],
        "delta": packet["sd"] * 0.5,
    }
    design, root = tmp_path / "d", tmp_path / "run"
    args = (design, root)
    run = registered.run
    _write(design, d)
    with pytest.raises(ValueError):
        run("register", *args)
    a = {"y": packet["a"].pop("y")}
    _write(design, d)
    start = run("register", *args)
    assert start == run("register", *args)
    assert not (root / "forecasts.json").exists()
    path = _write(tmp_path / "a", a)
    reg = start["registered"]
    with pytest.raises(ValueError, match="Changed release"):
        run("issue", *args, "wrong", path)
    issued = run("issue", *args, reg, path)["issued"]
    b = _write(tmp_path / "b", source.outcomes)
    call = ("assess", *args, reg, path, issued, b)
    out = run(*call)
    assert out == run(*call)
    assert out["decision"]["alpha"] == 0.025
    result = json.loads((root / "assessment.json").read_text())["value"]
    if regime == "tied":
        assert out["decision"]["class_probabilities"]["effect"] is None
    else:
        assert out["decision"]["depth"] == 2
        assert result["assessment"]["conditional_probability"]["consistent"] < 0.05
        if regime == "step":
            assert (
                result["independent_response_probabilities"]["material_history"] is None
            )
            assert out["decision"]["class_probabilities"]["history"] > 0.95
    a["y"][0][4] += 1
    _write(path, a)
    with pytest.raises(ValueError, match="commitment"):
        run(*call)
    d["prior"]["delta"] *= 2
    _write(design, d)
    with pytest.raises(ValueError):
        run(*call)
