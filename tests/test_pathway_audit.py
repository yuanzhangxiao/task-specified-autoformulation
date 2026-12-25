"""Retain weak graph projections without assigning a full-mechanism score."""

from dataclasses import replace

import pytest

from scripts.pathway_assessment.audit import examine
from tests.test_pathway_public import fixture


def test_projection_does_not_certify_the_location_of_a_hidden_loss():
    c = fixture(False)
    graph = {
        "required": [[["one", "two", "delayed_path"]]],
        "excluded": [],
        "paths": "represented",
        "graph_scope": "conservative",
        "probability": "no_declared_likelihood",
        "scientific_conclusion": "unresolved",
        "necessary_conditions": "no_obstruction_found",
    }
    sample = replace(c, graph=graph, names={"one": "a", "two": "b"})
    r = examine(sample)
    assert r["whole"]["probability"] is None
    assert r["frozen"]["paths"] == "represented"
    m = r["components"]["mechanism/1/delayed_removal"]
    assert m["needs_additional_mechanism_evidence"]
    assert m["graph_projection"] == [("a", "b", "delayed_path")]
    with pytest.raises(ValueError, match="disagree"):
        examine(replace(sample, graph=graph | {"required": []}))
