"""Closed forecast chains and zero-motion summaries."""

from collections import defaultdict
from types import SimpleNamespace

import pytest

from scripts.discovery_llm import protocol as p
from scripts.information_revision import comparison as c
from scripts.joint_admission import outcomes


def test_counts_fallback_zero_and_exact_incumbent():
    rows = [{"targets": {"X": [0.0, 1.0, 2.0]}}]
    m = {
        str(i): {
            "forecast": {
                "curve": {
                    "time": [0.0, 1.0, 2.0],
                    "targets": {"X": [0.0, 0.0, 0.0]},
                    "fallback": True,
                },
                "served": "persistence",
            }
        }
        for i in range(4)
    }
    truth = {"X": [[0.0, 1.0, 2.0]] * 4}
    scores = c.scores(m, truth, c.variances(rows))
    scores["decomposition"] = {}
    base = SimpleNamespace(rows=rows)
    by = defaultdict(list)
    case = {"models": {"guarded": 1, "joint": 1}, "completion": {}}

    def run(curve):
        outcomes._record(
            by,
            {"batch": "b"},
            base,
            None,
            {"truth": truth, "guarded": curve},
            "k/r",
            case,
            "joint",
            m,
            scores,
            {},
        )

    run(m)
    assert len(by["features"]) == 8 and len(by["events"]) == 4
    assert not any(e["changed"] for e in by["events"])
    assert all(not v["primary"] and v["absolute_steps"] is None for v in by["features"])
    assert p.digest(by)
    with pytest.raises(ValueError, match="Mismatched"):
        run({})
    with pytest.raises(ValueError, match="Mismatched"):
        outcomes._check(False)


def test_reject_unreplayed_submission(tmp_path):
    base = tmp_path / "home"
    other = tmp_path / "public"
    base.mkdir()
    other.mkdir()
    forecasts = base / "release-forecasts.json"
    forecasts.write_bytes(p.encode({"replayed": False}))
    here = other / "scoring-release.json"
    here.write_bytes(p.encode({"submission": p.sha(forecasts)}))
    with pytest.raises(ValueError, match="Mismatched"):
        outcomes._bundle(base, other, p.sha(here))
