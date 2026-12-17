"""Allow missing response shapes while retaining the original input gains."""

from copy import deepcopy

import pytest

from autoformalism.staged_topology import content_hash
from scripts import response_trials as trials
from tests.test_candidate_fitting import _case


def test_existing_gain_is_optimized_once_and_can_be_replaced():
    c, spec, rows = _case()
    original = deepcopy(spec)
    block = trials.control.coordinates(spec["formula"], "u", "y", [])
    arms = trials.alternatives(
        c, spec, spec["formula"]["parameters"], {"driver": "u", "target": "y"}, block
    )
    assert spec == original
    assert [a["name"] for a in arms] == ["unchanged", "filtered", "both"]
    assert arms[0]["active"] == ["b"]
    assert "b" not in arms[1]["spec"]["formula"]["parameters"]
    assert "u" not in arms[1]["spec"]["graph"]["sources"]["y"]
    assert set(arms[2]["active"]) == {"b", "revisionGain0", "revisionLogRate"}
    for arm in arms:
        assert not trials.fitting.analyze_support(c, arm["spec"], rows)[
            "missing_inputs"
        ]


def test_two_direct_routes_do_not_silently_duplicate_a_gain():
    c, spec, _ = _case()
    spec["formula"]["equations"]["y"] += "+x*u"
    spec["formula"]["parameters"]["x"] = 0.0
    block = trials.control.coordinates(spec["formula"], "u", "y", [])
    with pytest.raises(ValueError, match="duplicate"):
        trials.alternatives(
            c,
            spec,
            spec["formula"]["parameters"],
            {"driver": "u", "target": "y"},
            block,
        )


def test_peak_at_endpoint_and_signed_differences():
    curves = [
        {
            "trajectory_id": key,
            "time": [1, 3, 8],
            "observed": {"r": observed},
            "predicted": {"r": predicted},
        }
        for key, observed, predicted in [
            ("a", [5, 5, 5], [5, 5, 5]),
            ("b", [5, 4, 1], [5, 3, 2]),
        ]
    ]
    outcome = trials._trace(curves, {"on": "b", "off": "a", "start": 1, "target": "r"})
    assert outcome["at_peak"] == -3 and outcome["peak_index"] == 1
    assert outcome["rise_rmse"] == 1 and outcome["recovery_rmse"] is None


def test_synthetic_weak_response_stops_at_the_same_equation(tmp_path):
    c, spec, rows = _case()
    rows[0]["inputs"]["d"][1] = 2.25
    rows[0]["targets"]["y"] = [3, 4.625, 6.25, 7.25]
    parent = trials.fitting.fit_candidate(c, spec, rows, calls_per_start=90)
    from autoformalism.research.integrated_specification import assess

    packet = {
        "contract": c,
        "train": rows,
        "responses": trials.joint_construction.requests(c, rows, assess(c, rows)),
    }
    assert trials.investigate(tmp_path, packet, spec, parent, "fit").get("skip")
    parent["fit"]["parameters"]["b"] = 0.8
    selected = trials.integrated_recovery._selected(parent)
    bad = trials._engines(packet, spec, 100)[0]
    result = bad.replay(parent["fit"])
    selected.update(trials.fitting._describe(bad, *result))
    parent["fit"] = selected["fit"]
    result = trials.investigate(tmp_path, packet, spec, parent, content_hash(parent))
    assert [a["name"] for a in result["arms"]] == ["unchanged"]
    assert result["arms"][0]["passed"]
    assert result == trials.investigate(
        tmp_path, packet, spec, parent, content_hash(parent)
    )
    with pytest.raises(ValueError, match="receipt"):
        trials.investigate(
            tmp_path, packet | {"train": rows[1:]}, spec, parent, "stale"
        )
