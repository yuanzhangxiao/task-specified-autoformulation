"""Scoring never passes omitted outcomes to a predictor."""

import numpy as np
import pytest

from scripts.graph_release import replay
from tests.test_graph_release_construct import records


def test_scored_over_post_initial_samples_only():
    data = records()
    scales = replay.deviations(data[1:])
    row = data[0]

    def run(signals):
        assert signals[0].keys() == {
            "initial",
            "inputs",
            "time",
            "auxiliaries",
            "covariates",
        }
        assert signals[0]["initial"] == {"y": 2}
        assert len(signals) == 1
        return [{"y": [-600.0] + [2.0] * 16}]

    result = replay.score(row, "warning", scales, run)
    assert result["per_target"] == result["persistence"]
    assert result["status"] == "forecast"
    assert result["nmse"] == pytest.approx(
        np.mean((np.asarray(row["targets"]["y"])[1:] - 2) ** 2) / scales["y"] ** 2
    )


def test_failed_missing_different_from_abstentions():
    row = records()[0]
    with pytest.raises(ValueError, match="variance"):
        replay.deviations(records(pattern="constant"))
    with pytest.raises(ValueError, match="Scoring"):
        replay.score(row, "original", {"z": 1.0}, lambda _: [])
    assert (
        replay.score(row, "abstain", {"y": 1.0}, lambda _: pytest.fail())["status"]
        == "abstained"
    )
    for output in [[{}], [{"y": [1.0]}], [{"y": [np.inf] * 17}]]:
        q = replay.score(row, "original", {"y": 1}, lambda _, answer=output: answer)
        assert q["status"] == "failed" and q["nmse"] is None
