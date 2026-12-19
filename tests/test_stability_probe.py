"""Conditional stability checks never fit a new model on omitted outcomes."""

from copy import deepcopy

import pytest

from autoformalism.research import neutral_edits
from scripts import stability_probe as probe
from tests.test_matched_level_refit import ordinary as ordinary
from tests.test_run_coupled_refits import system as system
from tests.test_run_matched_revisions import _packet

__all__ = ["ordinary", "system"]


def test_split_never_removes_protected_pair():
    ids = [f"train_{i}" for i in range(12)]
    pairs = [{"on": ids[0], "off": ids[9]}]
    result = probe.split(ids, pairs)
    assert result == probe.split(ids[::-1], pairs)
    assert {k for g in result for k in g["held"]} == set(ids) - {ids[0], ids[9]}
    assert all(set(g["fit"]) | set(g["held"]) == set(ids) for g in result)
    assert all(not set(g["fit"]) & set(g["held"]) for g in result)
    with pytest.raises(ValueError):
        probe.split(ids[:-3], pairs)
    assert probe.split(ids[:4], []) != []
    assert not probe.split(ids[:3], [])


def test_tangents_and_protection_use_inner_rows_only(ordinary):
    p = _packet(probe.ordinary._packet(ordinary))
    edit = neutral_edits.menu(p, "y")[0]
    rows = [r["trajectory_id"] for r in p["train"]]
    shot = probe.refit(p, edit["spec"], rows, "y")
    assert shot["status"] == "nominated"
    assert edit["gain"] not in shot["control"]["parameters"]
    assert shot["revision"]["parameters"][edit["gain"]] != 0
    p2 = deepcopy(p)
    extra = deepcopy(p2["train"][0])
    extra["trajectory_id"] = "train_8"
    extra["targets"]["y"][-1] = 9000
    p2["train"].append(extra)
    assert shot == probe.refit(p2, edit["spec"], rows, "y")
    with pytest.raises(ValueError, match="overlap"):
        probe.score({}, shot, p["train"])
    with pytest.raises(ValueError, match="inner"):
        probe.refit(p, edit["spec"], [*rows, "train_4"], "y")


def test_pair_derivative_on_restricted_equations(system):
    packet = _packet(system)
    edit = neutral_edits.menu(packet, "z")[0]
    rows = [r["trajectory_id"] for r in packet["train"]]
    with pytest.raises(ValueError, match=r"protected|schedule|fixed"):
        probe.refit(packet, edit["spec"], rows[:-1], "z")
    shot = probe.refit(packet, edit["spec"], rows, "z")
    assert shot["status"] == "below_threshold"


def test_warm_arms_start_from_common_unchanged_model(ordinary):
    from scripts import stability_warm as warm

    p = _packet(probe.ordinary._packet(ordinary))
    edit = neutral_edits.menu(p, "y")[0]
    rows = [r["trajectory_id"] for r in p["train"]]
    shot = warm.refit(p, edit["spec"], rows, "y")
    assert shot["control"]["before"] == shot["revision"]["before"]
    assert shot["revision"]["objective"] < shot["control"]["objective"]
    assert shot["control"]["terminal_matches"]
    assert shot["revision"]["terminal_matches"]
    assert edit["gain"] not in shot["control"]["parameters"]
    assert shot["revision"]["parameters"][edit["gain"]] != 0
