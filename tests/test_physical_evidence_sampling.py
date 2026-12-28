import numpy as np
import pytest

from scripts.physical_evidence import sampling


def test_rank_schedule_and_optimize_on_traces_alone():
    clocks = [np.arange(11) for _ in range(12)]
    groups = list("cdefghibxkqa")
    cols = np.hstack([np.arange(11) + j for j in range(12)])
    traces = {"x": np.sin(cols), "r": cols}
    plan = sampling.design(clocks, groups, traces)
    ix = plan["assessment"]["2"]["indices"]
    assert len(plan["pilot"]) == 12 and len(ix) == 16
    assert set(ix).issubset(plan["complete"])
    assert not set(plan["pilot"]) & set(plan["complete"])
    assert ix[0] // 11 == groups.index(sorted(groups)[4])
    assert plan["assessment"]["2"]["separation"] > 0
    other = sampling.design(clocks, groups, {"x": cols, "r": cols * 2})
    assert other["assessment"]["1"] == {"reason": "no_separated_panel"}
    # Duplicating the same registered schedule adds no information.
    bigger = sampling.design(
        [*clocks, clocks[0]],
        [*groups, groups[0]],
        {k: np.r_[a, a[:11]] for k, a in traces.items()},
    )
    assert bigger == plan
    with pytest.raises(ValueError, match="distinct"):
        sampling.design(clocks, ["same"] * 12, traces)


def test_short_events_do_not_create_pseudo_replication():
    with pytest.raises(ValueError, match="collide"):
        sampling.positions(
            [np.arange(2)] * 3, list("abc"), (0.1, 0.2), pilot=False, pilot_size=1
        )
