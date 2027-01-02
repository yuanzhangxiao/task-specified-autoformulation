"""No change to slope, inputs, responses, reserves or the earlier reading."""

from dataclasses import replace

import pytest

from scripts.boundary_portfolio import approve
from scripts.robust_transfer import backup, menu
from tests.test_boundary_portfolio_derive import prior


def service(problem, pt):
    return {
        "mode": "combined",
        "primary": backup.name(pt),
        "selected": pt,
        "supported": menu.supported(problem, pt),
        "alternatives": [],
    }


def test_shift_preserves_training_response_and_all_protections():
    p, pt = prior()
    s = service(p, pt)
    out, info = approve.attempt(p, s)
    assert info["status"] == "certified", info
    assert out != s and out["alternatives"] == s["alternatives"]
    assert backup.protects(pt, out["selected"])
    assert info["displacement_errors"]["curve"]["max"] < 1e-9
    assert info["displacement_errors"]["matched"]["max"] < 1e-9
    assert not info["issues"]
    assert out == approve.attempt(p, s)[0]
    assert not approve.accepted({"max": 0.2, "rms": 0.0001})


def test_changed_commitment_is_a_hard_error_out_of_scope_reverts():
    p, pt = prior()
    s = service(p, pt)
    bad = replace(p, context=replace(p.context, limits=(object(),)))
    assert approve.attempt(bad, s) == (s, {"status": "outside_structural_scope"})
    with pytest.raises(ValueError, match="primary"):
        approve.attempt(p, s | {"primary": "lie"})
    with pytest.raises(ValueError, match="support"):
        approve.attempt(p, s | {"supported": not s["supported"]})
    p, pt = prior(return_path=True)
    s = service(p, pt)
    assert approve.attempt(p, s)[0] == s
