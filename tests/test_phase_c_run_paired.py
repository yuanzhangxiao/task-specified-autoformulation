"""A changed external schedule need not be an isolated intervention."""

import pytest

from scripts.phase_c_run import paired
from tests.test_graph_release_contrasts import _events


def test_record_simultaneous_and_late_supplementary_signals():
    rows = _events()
    rows[1]["targets"]["y"][2] = 6
    for i, r in enumerate(rows):
        r["auxiliaries"] = {"late": [0, 0, 0, i], "early": [0, i, 0, 0]}
    curves = [
        {"id": r["trajectory_id"], "method": "m", "fit": {"m": r["targets"]}}
        for r in rows
    ]
    (p,) = paired.summarize(rows, curves)
    assert p["observed"] == p["predicted"] == 6
    assert p["relative_error"] == 0
    assert p["auxiliaries"] == ["early"]
    assert sorted(p["all_auxiliaries"]) == ["early", "late"]
    with pytest.raises(ValueError):
        paired.summarize(rows, curves[:1])
