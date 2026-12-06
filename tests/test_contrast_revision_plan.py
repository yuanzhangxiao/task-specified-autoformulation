"""Exercise intervention attribution, causal support and conditional expansions."""

import numpy as np
import pytest

from autoformalism.research.contrast_revision_plan import plan_revisions
from autoformalism.research.public_signal_equations import Event
from autoformalism.research.witness_quadratic_fit import Problem


def case(z, index=2):
    def event(x, driver, y):
        return Event(np.arange(4.0), np.column_stack((x, driver)), np.asarray(y))

    events = {
        "train_mixed": event([0, 1, 2, 1], [0, 1, 1, 1], [0, -1, -1, -1]),
        "train_other": event([0] * 4, z, [0, -4, -4, -4]),
        "train_protected": event([0, 1, 2, 3], [0] * 4, [0] * 4),
    }
    problem = Problem(
        {"names": ["x", "z"]},
        events,
        np.zeros(0),
        np.zeros(0),
        {"x": 0.0, "z": 0.0},
        1,
        [],
        [],
    )
    term = {"inputs": ["x", "z"], "centers": [0.0, 0.0]}
    bound = {
        "weights": {"train_mixed": "1", "train_other": "-1"},
        "index": index,
        "sign": 1,
        "minimum_change": 1.0,
    }
    baseline = {k: np.zeros(4) for k in events}
    return problem, "x", term, [bound], baseline


def test_planner_derives_movable_event_without_channel_or_event_labels():
    p = plan_revisions(*case([0, 1, 3, 1]))
    (w,) = p["witnesses"]
    assert w["event"] == "train_mixed"
    assert w["error_lower_bound"] == pytest.approx(2)
    other = w["other_events"]["train_other"]
    assert other["required_delta_if_alone"] == pytest.approx(-2)
    assert other["observed_minus_baseline"] == -4
    assert other["sufficient_alone_toward_observation"]
    assert [f["terms"][1]["inputs"] for f in p["families"].values()] == [
        ["z"],
        ["z", "z"],
    ]
    assert all(
        "train_protected" not in f["active_events"] for f in p["families"].values()
    )
    assert p["followup"]["forcing_rank"]["rank"] == 3
    assert p["followup"]["trigger"] == "no_first_stage_fitting_admission"


def test_future_forcing_cannot_rescue_an_earlier_comparison():
    plan = plan_revisions(*case([0, 0, 1, 1], index=1))
    assert plan["witnesses"][0]["other_events"]["train_other"][
        "sufficient_alone_toward_observation"
    ]
    assert plan["families"] == {} and plan["followup"] is None


def test_between_knot_forcing_counts_and_a_collinear_union_stops():
    problem, focus, term, bounds, base = case([2, 2, 2, 2], index=1)
    problem.events["train_mixed"].signals[:] = [[1, 0], [0, 2], [0, 2], [0, 2]]
    result = plan_revisions(problem, focus, term, bounds, base)
    assert result["witnesses"][0]["active_members"] == ["train_mixed"]
    # At the start the between-knot mixed pulse cannot yet affect an output.
    plan0 = plan_revisions(problem, focus, term, [bounds[0] | {"index": 0}], base)
    assert not plan0["families"]
    # On a separate dataset z is always 0 or constant 2 per event. The two
    # individual expansions leave independent columns alongside x*z but
    # z*z = 2*z everywhere so adding both brings no new forcing.
    problem.events["train_mixed"].signals[:, 1] = 2
    result = plan_revisions(problem, focus, term, bounds, base)
    assert len(result["families"]) == 2 and result["followup"] is None
    assert result["trace"][-1]["forcing_rank"]["rank"] == 2


def test_fit_states_and_time_grids_are_verified():
    problem, focus, term, bounds, base = case([0, 1, 2, 3])
    problem.events["train_other"].time[1] += 0.5
    with pytest.raises(ValueError, match="aligned fitting times"):
        plan_revisions(problem, focus, term, bounds, base)
    with pytest.raises(ValueError, match="protected interventions"):
        plan_revisions(
            problem, focus, {"inputs": ["x"], "centers": [0.0]}, bounds, base
        )
