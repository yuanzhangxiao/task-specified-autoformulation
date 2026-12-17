"""A fitted heating branch can hide a receiver error behind excess input gain."""

import pytest

from autoformalism.research import transfer_recovery as recovery
from tests.test_heat_recovery import study_pool


def study_compensation() -> tuple[dict, list[dict], dict[str, recovery.Source]]:
    """Give one lineage two upstream alternatives and one retained baseline.

    The boosted fit has the lower mean training error, so it supplies the
    safeguards. The exact coil is a replayed alternative, not a second set of
    caps. Both options remain eligible before changing the room dynamics.
    """
    contract, spec, rows, _, (exact, boosted) = study_pool()
    fits = {"exact": exact["fit"], "boosted": boosted["fit"]}
    return contract, rows, {"heater": recovery.Source(spec, fits, [boosted])}


def test_swapping_only_the_heater_gain_exposes_opposing_errors():
    result = recovery.run(*study_compensation())
    assert result["training_only"] and not result["promoted"]
    branches = {row["arm"]: row for row in result["branches"]}
    exact, boosted = branches["exact"], branches["boosted"]
    assert boosted["nmse"] < exact["nmse"]
    for row in (exact, boosted):
        assert row["status"] == "review_child"
        assert "parallel_cooperative" in row["passing"]
    for a, b in zip(
        exact["upstream_responses"], boosted["upstream_responses"], strict=True
    ):
        assert a["adequate"] and b["adequate"]
        for metric in ("peak", "waveform"):
            assert a[metric] == pytest.approx(0)
            assert b[metric] == pytest.approx(0.05)

    # The receiver coefficients stay fixed in each replay. Restoring the
    # correct power calibration makes the room prediction worse.
    swaps = [
        s
        for s in result["swaps"]
        if s["receiver"] == boosted["checkpoint"]
        and s["family"] == "parallel_cooperative"
    ]
    assert swaps
    for s in swaps:
        assert s["donor"] == exact["checkpoint"]
        assert s["diagnostic_only"] and s["status"] == "replayed"
        assert s["changed"] == {"efficiency": 1.0}
        assert len(s["before"]) == 2
        for before, after in zip(s["before"], s["after"], strict=True):
            assert before["on"] == after["on"] and before["target"] == "room"
            assert before["peak"] < after["peak"]
            assert before["waveform"] < after["waveform"]
