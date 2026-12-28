"""Check that forced revisions cannot change the original treatment."""

import pytest

from scripts.mechanism_integration import extend


@pytest.mark.parametrize("trigger", [False, True])
def test_same_opportunity_and_protection(monkeypatch, trigger):
    action = "construct" if trigger else "retain"
    monkeypatch.setattr(extend.revise, "disposition", lambda x: action)
    decision = {
        "charged": extend.CHARGE,
        "changes": {"protected": True},
        "forecast": "fit",
    }
    previous = decision | {
        "last": "ok",
        "method": "static",
        "action": action,
        "charged": extend.CHARGE * trigger,
    }
    assert extend.contrast({}, previous, decision, "ok") == trigger
    for update in [{"charged": 0}, {"changes": {"protected": False}}]:
        with pytest.raises(ValueError, match="eligibility"):
            extend.contrast({}, previous, decision | update, "ok")
    if trigger:
        with pytest.raises(ValueError, match="differs"):
            extend.contrast({}, previous, decision, "different")
        with pytest.raises(ValueError, match="differs"):
            extend.contrast({}, previous, decision | {"forecast": "another"}, "ok")
    else:
        assert not extend.contrast(
            {}, previous, decision | {"forecast": "new"}, "different"
        )
