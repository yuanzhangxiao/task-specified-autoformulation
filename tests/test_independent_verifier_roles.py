"""Conclusions concern explicit obligations, not every useful possible input."""

from scripts.independent_verifier import roles
from tests.test_independent_verifier_link import example


def test_do_not_promote_optional_or_prohibited_paths():
    b, _ = example()
    req = {"source": "y2", "target": "y1", "role": "required", "kind": "negative_path"}
    assert roles.required_arcs(b, {"checks": [req]}) == [("y2", "y1")]
    for row in (
        req | {"source": "u1"},
        req | {"role": "optional"},
        req | {"role": "forbidden"},
    ):
        assert not roles.required_arcs(b, {"checks": [row]})
    graph = {("y2", "z1"), ("z1", "y1")}
    assert roles.contains(graph, [("y2", "y1")])
    assert not roles.contains(graph, [])
    assert not roles.contains(graph, [("y2", "y1"), ("y1", "y2")])
