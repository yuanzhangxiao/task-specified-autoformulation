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


def test_doubling_and_a_finite_plateau_are_separate_properties():
    from scripts.hypothesis_expansion import balance

    claim = {
        "onset": "flat_tangent",
        "after": "declining",
        "doubling": "less_than_twice",
    }
    control = balance.witness(claim)
    cubic = control | {"drive": "v", "loss": "v**3"}
    curved = control | {"drive": "v", "readout": "v**2/(1+v)"}
    for law in (control, cubic, curved):
        assert balance.assess(claim, balance.parse(law))["status"] == "certified"
    assert supplement.plateau(control)
    assert not supplement.plateau(cubic)
    assert not supplement.plateau(curved)
    f = certificate.original()["saturating"]
    assert supplement.plateau(f)
    assert not supplement.plateau(f | {"direct": "v"})
    assert not supplement.plateau(certificate.original()["serial"])
    assert supplement.plateau(certificate.original()["single"] | {"readout": "v/(1+v)"})
