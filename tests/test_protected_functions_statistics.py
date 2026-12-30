"""Family-level sampling, paired means, and complete coverage in a toy comparison."""

from statistics import mean

import numpy as np
import pytest

from scripts.protected_functions import statistics as s
from scripts.scratch_transfer.registry import REPS


def test_family_omissions_ratios_and_denominator():
    first = {"a": 3.0, "b": 0.5, "c": 1.0, "d": 0.5}
    second = {"a": 2.0, "b": 2.0, "c": 0.5, "d": 0.5}
    blocks = {"a": "ab", "b": "ab", "c": "cd", "d": "cd"}
    result = s.paired_interval(first, second, blocks)
    assert result["leave_out"] == {"ab": 0.25, "cd": -0.25}
    assert result["absolute"] == [-0.25, 0.25]
    assert result["relative"] == [-0.125, 0.5]
    assert result["valid"] == 20000 and not result["within_one_percent"]
    assert result == s.paired_interval(
        dict(reversed(list(first.items()))), second, blocks
    )
    none = s.paired_interval(first, dict.fromkeys(second, 0), blocks)
    assert none["relative"] is None and none["valid"] == 0
    with pytest.raises(ValueError, match="famil"):
        s.paired_interval(first, second, dict.fromkeys(first, 1))


def test_repetitions_cannot_stand_in_for_separate_systems():
    groups = {k: i // 2 for i, k in enumerate("abcd")}
    roster = {}
    for i, k in enumerate(groups):
        row = {}
        for a in (*s.SIMPLE, *s.HYBRID):
            for j, label in enumerate(s.labels(a)):
                worse = a == "protected" and i == 0 and j == 1
                row[label] = {
                    "nmse": 2.0 + 0.03 * worse,
                    "effects": {"A": {"nmse": 0.1}, "B": {"nmse": 0.01}},
                    "events": {"0": {"supported": not worse, "fallback": worse}},
                }
        roster[k] = row
    estimates = s.summarize(roster, groups)
    info = estimates["arms"]["protected"]
    assert info["events"] == len(REPS) * 4 and info["fallback"] == 1
    assert info["mean"] == pytest.approx(2.0025)
    assert mean(info["rep_means"]) == pytest.approx(info["mean"])
    comparison = estimates["comparisons"]["protected-library"]
    assert comparison["interval"]["within_one_percent"]
    assert comparison["counts"] == {"loss": 1, "tie": 3}
    assert comparison["repeat_counts"] == {"loss": 1, "tie": 11}
    assert comparison["coverage"] == {"supported_lost": 1, "fallback_gained": 1}
    assert not np.isnan(comparison["relative"])
    with pytest.raises(ValueError, match="Unknown"):
        s.labels("invalid")
    del roster["a"]["algorithm"]
    with pytest.raises(ValueError, match="roster"):
        s.summarize(roster, groups)
