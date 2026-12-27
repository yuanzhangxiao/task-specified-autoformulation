"""Review sampling should be reproducible and ignore controller grades."""

import math

import pytest

from scripts.effect_verifier.panel import sample


def test_roster():
    rows = {
        "a": ("a", 0.02),
        "b": ("a", 0),
        "parent": ("other", 0),
        "e": ("x", 0.5),
        "s": ("x", 0.01),
        "d": ("d", 0.01),
        "c": ("c", 0.1),
        "f": ("f", 0.2),
        "g": ("g", 0.3),
    }
    got = sample(rows, {"a"})
    assert got == sample(dict(reversed(list(rows.items()))), {"a"})
    assert got["s"] == got["d"] == "loss"
    assert len(got) == 4 and not {"a", "b", "parent", "e"} & got.keys()
    assert list(got.values()).count("hash") == 2
    assert sample(rows, rows.keys()) == {}
    with pytest.raises(ValueError, match="roster"):
        sample(rows, {"z"})
    with pytest.raises(ValueError, match="Invalid"):
        sample(rows | {"u": ("t", math.inf)}, set())
