"""A fit dominated globally can still be an essential competing explanation."""

import numpy as np
import pytest

from scripts.fit_skip_replay import load, loss_replay


def _run(floor=(0.1, 0.5, 0.6, 0.25), after=(0.25, 0.5, 0.8, 0.25)):
    return loss_replay(
        np.array([0.25, 0.5, 0.9, 0.6]),
        [{"floor": v, "identical": v / 2} for v in floor],
        np.array(after),
        np.array([1, 2, 3, 4]),
        labels=[[True], [False], [False], [True]],
    )


def test_strict_global_dominance_and_per_hypothesis_ties():
    r = _run()
    assert r["skipped"] == [1, 2] and r["saved"] == 5
    assert r["history_only"] == 1
    assert r["within_pattern"] == [2]
    assert r["winner"] == 0.25


@pytest.mark.parametrize(
    "kwargs",
    [
        {"floor": (0.1, 0.5, 0.81, 0.25)},
        {"floor": (0.1, np.nan, 0.6, 0.25)},
        {"after": (0.3, 0.5, 0.8, 0.25)},
        {"after": (0.2, 0.49, 0.8, 0.25)},
        {"after": (0.2, np.nan, 0.8, 0.25)},
    ],
)
def test_invalid_screens_stop_the_replay(kwargs):
    with pytest.raises(ValueError, match="certificate"):
        _run(**kwargs)


def test_missing_archive_is_not_a_zero_cost_result(tmp_path):
    with pytest.raises(FileNotFoundError):
        load(tmp_path, {})
