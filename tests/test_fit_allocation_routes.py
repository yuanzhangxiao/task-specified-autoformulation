"""The schedule selected online is one of a fully auditable set of schedules."""

import pytest

from scripts.fit_allocation import contest, routes
from tests.test_fit_allocation_contest import scenario


def test_routing_from_funded_profiles_only():
    data, ideas, reference, plans = scenario()
    row = contest.compare(data, ideas, reference, plans)
    choices = routes.alternatives(data, reference, row, plans)
    assert len(choices["rows"]) == 8
    for name, rule in choices["rows"].items():
        assert set(rule["available"]) == {"6-6-6-3", "6-6-6-5"}
        assert (
            rule["available"][rule["chosen"]]["model"] == row["complete"][name]["model"]
        )
    row["complete"]["LF829_guarded"]["ledger"]["charges"][0] += 1
    with pytest.raises(ValueError, match="static replay"):
        routes.alternatives(data, reference, row, plans)


def test_finite_action_paths():
    with pytest.raises(ValueError, match="budget"):
        routes.static((5, 7, 1, 2))
    with pytest.raises(ValueError, match="budget"):
        routes.static((1, 2))
    assert routes.leaves(routes.static((6, 3, 4, 0))) == {(6, 3, 4, 0)}
