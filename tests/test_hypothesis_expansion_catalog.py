"""No credit for a deterministic backup in a failed model-generated slot."""

import pytest

from scripts.hypothesis_expansion import catalog as lib
from scripts.hypothesis_expansion import certificate as cert


def test_scope_and_provenance():
    source = cert.original()["single"]
    claims = [
        {"onset": "flat_tangent", "doubling": "more_than_twice", "after": "declining"},
        {"onset": "jump", "doubling": "less_than_twice", "after": "declining"},
    ]
    plan = {
        "mapping": {"graph": "role1", "graph2": "role2"},
        "slots": [
            {
                "role": f"role{k + 1}",
                "claim": p,
                "old": [],
                "calls": {"primary": f"p{k}", "direct": f"d{k}"},
            }
            for k, p in enumerate(claims)
        ],
    }
    ok = {"status": "proposed", "row": source | {"readout": "v**3"}}
    answers = {
        "p0": ok,
        "p1": ok,
        "d0": {"status": "declined"},
        "d1": {"status": "proposed", "row": source | {"drive": "v/v"}},
    }
    data = lib.analyze(plan, answers)
    assert len(data["library"]) == 6
    for key, n in [
        (lib.BASE, 4),
        (lib.AUTO, 5),
        ("primary", 5),
        ("direct", 4),
        (lib.BOTH, 5),
        (lib.ALL, 6),
    ]:
        assert len(lib.choices(data, key, "role2")) == 4
        assert len(lib.choices(data, key)) == len(lib.choices(data, key, "role1")) == n
    bad = data["slots"][1]["offers"]
    assert bad["primary"]["status"] == "counterexample"
    assert bad["direct"]["status"] == "outside_grammar"
    assert bad[lib.AUTO]["status"] == "outside_class"
    with pytest.raises(ValueError):
        lib.analyze(plan, answers | {"p2": ok})
    with pytest.raises(ValueError):
        lib.choices(data, lib.AUTO, "unknown")
