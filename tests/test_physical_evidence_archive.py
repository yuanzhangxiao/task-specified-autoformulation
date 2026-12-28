from copy import deepcopy

import numpy as np
import pytest

from scripts.formal_evaluation import identity as ids
from scripts.physical_evidence import archive


def reports():
    def report(tag):
        claim = {
            "citation": "claim_1",
            "kind": "route",
            "role": "required",
            "actor": "internal",
            "source": "u",
            "target": "y",
            "status": "consistent",
        }
        return {
            "mapping": {"revision": {"forecast": "f"}},
            "primary": "revision",
            "reading": {},
            "limits": [],
            "models": {
                "f": {
                    "fit": {"option": {"key": tag}, "result": {"theta": [1]}},
                    "findings": [{"participants": ["z"], "claim": claim}],
                    "mathematical_grade": "supported",
                }
            },
        }

    return {"first": report("A"), "second": report("B")}


def test_role_cannot_be_claimed_by_name_or_posthoc_choice():
    samples = reports()
    d = archive.nominate(samples, "first")
    assert len(d["competing"]) == 1
    assert (
        archive.nominate(
            {"first": samples["first"], "same": samples["first"]}, "first"
        )["competing"]
        == []
    )
    samples["second"]["models"]["f"]["findings"][0]["participants"].append("z2")
    assert archive.nominate(samples, "first")["status"] == "ambiguous_actor"
    samples["first"]["models"]["f"]["findings"][0]["claim"]["role"] = "optional"
    assert archive.nominate(samples, "first")["status"] == "no_unique_required_role"
    samples["first"]["models"]["f"]["mathematical_grade"] = "open"
    assert (
        archive.nominate(samples, "first")["status"] == "unsupported_mathematical_role"
    )
    samples["second"]["limits"] = ["different"]
    with pytest.raises(ValueError, match="agreement"):
        archive.nominate(samples, "first")


def test_verify_roles_against_both_sensor_grids():
    d = archive.nominate(reports(), "first")
    d.update(
        events=["1"], lengths=[2], groups=["g"], pins={"p": "first", "q": "second"}
    )
    trace = [1.0, 2.0]
    for m in d["models"].values():
        m["trace"] = dict.fromkeys(archive.PARTS, ids.content_hash(trace))
    specs = dict(d["claim"])
    link = {"citation": specs.pop("citation"), "claim": specs}
    receipts = {}
    for tag in d["pins"].values():
        receipts[tag] = {
            "groups": ["g"],
            "lengths": [2],
            "events": ["1"],
            "packet": "other",
            "interpretation": tag,
            "method": archive.sensors.sources(),
            "observations": {"obj": [5.0, 3.0]},
            "references": {"obj": {"links": [link]}},
            "models": {
                "f": {
                    v: {
                        "parts": parts,
                        "coordinates": {"z": trace},
                        "status": "ready",
                        "sensors": {"obj": {"assignment": {"eligible": ["z"]}}},
                    }
                    for v, parts in archive.PARTS.items()
                }
            },
        }
    assert archive.linked(d, receipts) == ("obj", "linked")
    copy = deepcopy(receipts)
    for body in copy.values():
        body["references"]["obj"]["links"] = []
    assert archive.linked(d, copy) == (None, "no_unique_sensor_link")
    changed = deepcopy(receipts)
    changed["second"]["models"]["f"]["refined"]["coordinates"]["z"] = [1.0, 3.0]
    with pytest.raises(ValueError, match="trace"):
        archive.linked(d, changed)
    changed = deepcopy(receipts)
    changed["second"]["models"]["f"]["primary"]["sensors"]["obj"] = {
        "assignment": {"eligible": ["z", "z2"]}
    }
    assert archive.linked(d, changed) == (None, "unverified_participant")
    with pytest.raises(ValueError, match="Missing"):
        archive.linked(d, {"first": receipts["first"]})


def test_public_proxy_tracks_every_observed_channel_without_names():
    row = {
        "time": [4.0, 6.0],
        "targets": {"foo": [2.0, 3.0]},
        "inputs": {"a": [2.0, 5.0]},
        "auxiliaries": {"j": [1.0, 2.0]},
        "covariates": {"q": 0.7},
    }
    x = archive.public_proxy([row])
    np.testing.assert_array_equal(x, [[0, 2, 2, 1, 0.7], [2, 5, 3, 2, 0.7]])
    with pytest.raises(ValueError):
        archive.public_proxy([row, row | {"auxiliaries": {}}])
