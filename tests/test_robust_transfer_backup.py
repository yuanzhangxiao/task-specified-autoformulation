"""Cached alternates never come from an unapproved arm or later observations."""

from copy import deepcopy

import pytest

from scripts.robust_transfer import backup
from tests.test_protected_functions_routes import matched_problem


def test_archive_reverified_locked_rank_and_preserves_binding():
    p, _, parent = matched_problem()
    trial = {"option": {"model": parent["model"]}, "result": parent["result"]}
    old = backup.collection(p, {"trials": {"a": trial}}, [parent, parent])
    assert len(old) == 1
    unsafe = deepcopy(old[0])
    unsafe["review"]["checks"][0]["status"] = "conflict"
    unsafe["result"]["theta"][0] = 1
    other = deepcopy(old[0])
    other["result"]["theta"][0] = 2
    other["result"]["loss"] = 0.5
    assert not backup.protects(parent, unsafe)
    num = {"fitted": {"theta": []}, "omission_loss": 0.6}
    order = backup.order("shield", parent, [unsafe, other, *old], num)
    assert order[0]["id"] == backup.name(other) and order[1]["id"].startswith(
        "invariant-"
    )
    assert order[::-1] == backup.order(
        "shield", parent, [*old, other, unsafe], num | {"omission_loss": 0.4}
    )
    assert backup.order("direct", parent, old, num) == []
    with pytest.raises(ValueError, match="changed"):
        backup.authenticate(p, old[0] | {"review": unsafe["review"]})


def test_no_silent_substitutions_and_no_promotion_on_a_missing_primary():
    p, _, parent = matched_problem()
    num = {"fitted": {"a": "numerical"}, "omission_loss": 0.3}
    route = backup.package(p, None, {"arms": {}}, "combined", [parent], num)
    assert not route["supported"] and len(backup.verify(route)) == 2
    for key in ("compact", "backup", "invariant"):
        with pytest.raises(ValueError, match="Unauthorized"):
            backup.verify(route | {"mode": key})
    with pytest.raises(ValueError, match="Repeated"):
        backup.verify(route | {"alternatives": route["alternatives"] * 2})
    with pytest.raises(ValueError, match="primary"):
        backup.verify(route | {"supported": True})
