"""Enrollment keys select the view without consulting fitted performance."""

import pytest

from scripts.mechanism_integration import grounding


def test_held_channels_need_one_independent_matching_experiment():
    cases = {"x": {"system": "opaque"}}
    row = {
        "system": "opaque",
        "tier": "easy",
        "law": "canonical",
        "naming": "named",
        "stride": 1,
        "percent": 0,
        "replicate": 0,
        "files": {"a": "b"},
        "primary": False,
    }
    others = {
        f"o{k}": row | {k: v}
        for k, v in [
            ("tier", "hard"),
            ("stride", 2),
            ("percent", 1),
            ("law", "B"),
            ("replicate", 1),
            ("naming", "opaque"),
        ]
    }
    assert grounding.paired(cases, {"m": row, **others}) == {"x": ("m", {"a": "b"})}
    with pytest.raises(ValueError, match="Require"):
        grounding.paired(cases, others)
    with pytest.raises(ValueError, match="Ambiguous"):
        grounding.paired(cases, {"m": row, "p": row})
    with pytest.raises(ValueError, match="Require"):
        grounding.paired(cases | {"y": cases["x"]}, {"m": row})
