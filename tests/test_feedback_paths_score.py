"""Neither target scaling nor effect summaries can borrow omitted outputs."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.feedback_paths import score
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator


def test_omitted_scores_only_use_fitting_scales():
    rows, _ = oscillator()
    r = rows[2]
    fit = [x["targets"]["position"] for x in rows[:2]]
    q = inputs(r)
    vals = np.array(r["targets"]["position"])
    guess = vals.copy()
    guess[1:] += 1.0
    p = {
        "predicted": {"position": guess.tolist()},
        "method": "linear",
        "origin": "algorithm",
        "fallback": False,
        "scientific_eligible": True,
    }
    arms = {"arms": dict.fromkeys(score.METHODS, p)}
    split = {"fit_indices": [0, 1], "request_indices": [2]}
    events = score.events(rows, brief(), split, [q], [arms])
    assert score.aggregate(events)["D"]["nmse"] == pytest.approx(1 / np.var(fit))
    later = deepcopy(rows)
    later[2]["targets"]["position"][1:] = (vals[1:] + 5).tolist()
    changed = score.events(later, brief(), split, [q], [arms])
    assert score.aggregate(changed)["H"]["nmse"] == pytest.approx(16 / np.var(fit))
    with pytest.raises(ValueError, match="schedule"):
        score.events(rows, brief(), split, [q | {"extra": "future"}], [arms])


def test_equal_system_and_family_weighting_and_ties():
    def task(x):
        e = {"nmse": x, "n": 8, "worst": 1.1 * x, "eligible": 8, "fallbacks": 0}
        arms = dict.fromkeys(score.METHODS, e)
        return dict.fromkeys(("A", "B", "full"), arms)

    results = score.stats({"i": task(1), "j": task(2), "k": task(6)}, {"j": "i"})
    summary = results["omitted"]
    assert summary["H-D"]["ties"] == 3
    assert summary["H"]["mean"] == 3
    assert summary["D"]["mean_by_group"] == 3.75
    assert summary["D"]["n"] == 48
