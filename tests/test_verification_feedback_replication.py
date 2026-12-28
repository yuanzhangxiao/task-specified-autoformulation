"""The post hoc correction may change nominations, never fitting inputs."""

import pytest

from scripts.verification_feedback import replication


def test_a_real_zero_is_preserved_and_only_missing_errors_are_relabelled():
    x = {"family": "shared_balance", "screen": 0.0, "seeds": [None, None]}
    y = x | {"seeds": [[1, 0], None]}
    a = {"options": {"free": x, "measured": y}, "counts": {"emitted": 2}}
    b = a | {"options": {"measured": y, "free": x | {"screen": None}}}
    assert replication.check_options(a, b) == 1
    for changed in [
        b | {"counts": {"emitted": 3}},
        b | {"options": b["options"] | {"measured": y | {"screen": None}}},
        b | {"options": b["options"] | {"measured": y | {"seeds": [[0, 0], None]}}},
        a,
    ]:
        with pytest.raises(ValueError, match="Unexplained"):
            replication.check_options(a, changed)
    with pytest.raises(ValueError, match="placeholder"):
        replication.check_options({"options": {"z": x | {"screen": 0.25}}}, b)


def test_overlapping_recipes_must_have_identical_results():
    assert replication.shared({"a": "1", "b": "2"}, {"b": "2", "c": "3"}) == {
        "original": 2,
        "corrected": 2,
        "identical": 1,
        "removed": 1,
        "new": 1,
    }
    for other in ({"a": "wrong"}, {"b": "x"}):
        with pytest.raises(ValueError, match="common"):
            replication.shared({"a": "1"}, other)
