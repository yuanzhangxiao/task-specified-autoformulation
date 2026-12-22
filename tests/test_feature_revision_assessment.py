"""An omitted trajectory can be scored but cannot affect fitting or the input."""

from copy import deepcopy

import pytest

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.feature_revision import assessment as a
from tests.test_protected_rehearsal_nominate import example


def test_disjoint_nonoverlap_and_future_measurement_is_not_supplied():
    s, *_ = example()
    r, others = s.rows[0], s.rows[1:]
    key = r["trajectory_id"]
    assert a._omitted(s.rows, others, [key]) == [r]
    with pytest.raises(ValueError, match="fit"):
        a._omitted(s.rows, s.rows, [key])
    with pytest.raises(ValueError, match="Invalid omissions"):
        a._omitted(s.rows, others, [key, key])
    b = deepcopy(r)
    b["targets"]["height"][-1] += 20
    assert inputs(b) == inputs(r)
    given = {
        "predicted": r["targets"],
        "design": content_hash(inputs(r)),
        "fallback": False,
    }
    assert a.assess([r], [given], s.scales, ["height"])["nmse"] == 0
    assert a.assess([b], [given], s.scales, ["height"])["nmse"] > 0
    with pytest.raises(ValueError, match="inconsistent"):
        a.assess([b], [given | {"design": "wrong"}], s.scales, ["height"])


def test_gains_and_losses_are_paired_and_failures_keep_denominator():
    s, *_ = example()
    r = s.rows[0]
    perfect = {
        "predicted": r["targets"],
        "design": content_hash(inputs(r)),
        "fallback": False,
    }
    flat = perfect | {"predicted": {"height": [0.0] * len(r["time"])}, "fallback": True}
    fail = {"design": perfect["design"], "unavailable": "missing"}

    def scored(record):
        return a.assess([r], [record], s.scales, ["height"])

    high, low, absent = map(scored, (perfect, flat, fail))
    assert low["fallback"] == [0] and high["fallback"] == []
    assert absent["nmse"] is None and absent["attempts"] == 1
    assert a._annotate(low, high)["gained"] == a._annotate(high, low)["lost"] != []
    assert a._annotate(high, absent) == {"status": "different_coverage"}


def test_aliases_use_distinct_models_only():
    decision = {
        "choices": {"x": {"rule": 1, "graph": {}}},
        "decisions": {"refit": {"selected": {"rule": {"choice": "x"}}}},
    }
    assert a.arms(decision)["refit"] == "x"
    assert a.arms(decision)["ordinary"] == a.BEFORE
    assert a.settings(decision) == {"x": {"primary": 1, "graph": {}}}
