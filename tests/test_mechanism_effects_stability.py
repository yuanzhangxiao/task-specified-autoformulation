"""Only a broken additive check should enter the precision experiment."""

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.mechanism_effects import stability
from tests.test_mechanism_effects_precision import fragile


def test_lost_digits_are_flagged_and_recovered_separately():
    s = fragile()
    earlier = {
        "a": {
            "m1": {"status": "algebraic"},
            "m2": {"status": "unresolved", "reason": "nonadditive"},
            "m3": {"status": "unresolved", "reason": "other"},
        }
    }
    assert stability.entries(earlier) == [("a", "m2")]
    r = stability.repeat(s, None, 16, True)
    assert r["max_sum_error"] < 1e-10
    assert r["rows"][0]["cancellation"] > 1e18
    assert r["rows"][0]["stats"]["full"]["direction"] == "positive"


def test_verify_cannot_hide_a_failed_sum(tmp_path):
    m = ids.write(
        tmp_path / "manifest.json",
        {"method": ids.content_hash(stability.method("a")), "items": []},
    )
    assert not stability.read(tmp_path, "a", m[ids.DIGEST], {})
    with pytest.raises(ValueError, match="Incomplete"):
        stability.read(
            tmp_path,
            "a",
            m[ids.DIGEST],
            {"a": {"x": {"status": "unresolved", "reason": "nonadditive"}}},
        )
