"""Certified loss predictions are additions to a second, separate library."""

from scripts.hypothesis_expansion import certificate, supplement


def test_union_adds_a_missing_response_and_never_drops_a_failed_slot():
    claim = {
        "onset": "flat_tangent",
        "after": "declining",
        "doubling": "less_than_twice",
    }
    other = claim | {"onset": "nonzero_slope", "doubling": "twice"}
    db = {
        "slots": [
            {"role": "x", "mode": "direct", "seed": 1, "side": s, "claim": h}
            for s, h in zip("AB", [claim, other], strict=True)
        ],
        "library": certificate.original(),
        "roles": {"x": {"control": [], "qwen": []}},
    }
    study = {
        "offers": [
            {
                "slot": 0,
                "checks": {
                    "guided": {"id": "new"},
                    "plain": {"status": "declined"},
                    "control": {"id": "new"},
                },
            }
        ],
        "roles": {"x": {"guided": ["new"], "plain": [], "control": ["new"]}},
    }
    result = supplement.profile(db, study)
    assert result["guided"]["distinct"] == result["control"]["distinct"] == 1
    assert result["plain"]["distinct"] == 0 and result["plain"]["slots"] == 1
