"""Standalone comparison tests, including refusal and adverse replay."""

from copy import deepcopy

import pytest

from scripts.cross_response import alternatives, policy, structure
from scripts.graph_release import example
from tests.test_cross_response_strict import setup


def test_task_does_not_invent_intervention_or_bypass_refusal(tmp_path):
    source = tmp_path / "example"
    example.make(source)
    root = tmp_path / "run"
    first = alternatives.fit(root, source / "public")
    assert first == alternatives.fit(root, source / "public")
    assert first["level_status"] == "no_prior_repair"
    assert first["alternative"] is None
    second = alternatives.fit(tmp_path / "second", source / "forbidden")
    assert second["registered_route"] == "abstain"
    assert second["alternative"] is None


def test_independent_review_rejects_unprotected_parameter_or_new_level_error():
    m, rows, ref, curves, pair, _ = setup()
    projected = policy._project(m, rows, curves, ref, pair)["model"]
    result = alternatives.verify(m, projected, rows, pair)
    assert result["model"] == projected
    fake = structure.bind(
        m, m["spec"], projected["fit"]["parameters"] | {"j": 0.9}, "bad"
    )
    with pytest.raises(ValueError, match="protected parameters"):
        alternatives.verify(m, fake, rows, pair)
    with pytest.raises(ValueError, match="automatic diagnostic"):
        alternatives.verify(m, projected, rows, deepcopy(pair) | {"on": pair["off"]})
    with pytest.raises(ValueError, match="response audit"):
        alternatives.verify(m, m, rows, pair)
    original = structure.bind(m, m["spec"], m["fit"]["parameters"] | {"k": 1.01}, "a")
    seed = structure.bind(
        m, m["spec"], m["fit"]["parameters"] | {"k": 1.0103, "g": -0.265}, "b"
    )
    ref, _ = alternatives.audit.baseline(original, rows)
    witness = alternatives.measure.priorities(ref)[0]
    with pytest.raises(ValueError, match="Individual error"):
        alternatives.verify(original, seed, rows, witness)
