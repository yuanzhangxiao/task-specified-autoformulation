"""Synthetic checks of the attribution split, including partial information."""

from pathlib import Path

import pytest

from scripts.integration_audit import synthesis


def trial():
    stage = {
        "material": True,
        "model": "identity",
        "loss": 0.4,
        "witnesses": [
            {"input": "u3", "target": "target", "missing": True, "peak_sd": 0.14}
        ],
    }
    return {
        "stages": dict.fromkeys(synthesis.STAGES, stage),
        "supported": True,
        "menu": {
            "status": "checked",
            "counts": {"pool": 2},
            "by_origin": {"algorithm": {"contradicted": 2}},
            "descriptor_drivers": {"target": ["u1"]},
            "first_screened": None,
        },
        "queue": {"counts": {"charged": 4}, "best_supported_active": None},
        "initial_work": {},
        "group": "graph",
        "gate": None,
        "repeats": [],
        "revision": "retain",
        "link": True,
        "compact_changed": False,
        "graph": [],
        "compact": [],
    }


def test_repeated_endpoint_with_different_evidence():
    x, y = trial(), trial()
    y["queue"].update(counts={"charged": 4, "declared": 2}, best_supported_active=0.51)
    y["menu"]["descriptor_drivers"]["target"].append("u3")
    item = synthesis.remaining({"first/s0": x, "first/s1": y})
    assert item["systems"]["first"]["endpoints"] == 1
    assert item["overall"]["counts"]["no_declared"] == 1
    assert item["overall"]["counts"]["missing_roots_absent_from_descriptors"] == 1
    assert item["overall"]["best_supported_active"] == 0.51
    assert synthesis.assignment("first/s0", x)["missing"] == "u3->target"
    assert list(synthesis.attempts("first/s0", x)) == []


def test_missing_endpoints_not_counted_and_source_is_immutable():
    assert synthesis.remaining({})["overall"]["assignments"] == 0
    with pytest.raises(ValueError, match="separate folder"):
        synthesis.run(Path("example"), "0" * 64, Path("example") / "table")
