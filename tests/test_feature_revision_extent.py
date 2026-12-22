"""All growth limits re-use sealed choices. They do not select using outcomes."""

from math import inf, nan

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.feature_revision import extent, ledger


def test_average_and_range_use_one_multiplier_over_the_whole_suite():
    assert extent.band([(inf, 0.5)]) == {"minimum": 1, "maximum": 1, "average": 1}
    assert extent.band([(inf, 1.1)]) == {"minimum": 0, "maximum": 1, "average": 0}
    both = [(inf, 1.02), (1.02, inf)]
    assert extent.band(both) == {"minimum": 0, "maximum": 0, "average": 0}
    actual = extent.band([(1.05, 1), (1, 0.99)])
    assert actual == {"minimum": 0, "maximum": 1, "average": pytest.approx(0.3)}
    assert extent.band([(0.5, inf), (0.9, 0.95)])["minimum"] == -2
    for illegal in (nan, -inf, -0.2):
        with pytest.raises(ValueError):
            extent.band([(illegal, 0)])
    with pytest.raises(ValueError):
        extent.band([], 0)


def test_refit_prefix_requires_original_receipts_and_order(tmp_path):
    tag = "shape-000-refit"
    item = sealed_write(
        tmp_path / (tag + ".json"),
        {"value": {"calls": 7, "mode": "refit", "tag": tag}},
    )
    trial = {"selected": None, "slots": [tag, "shape-000-term"]}
    data = {
        "decisions": {extent.AFTER: trial},
        "receipts": {tag: item["artifact_sha256"]},
    }
    assert extent._refit_work(tmp_path, data) == (1, 7)
    data["receipts"][tag] = "wrong"
    with pytest.raises(ValueError, match="receipt"):
        extent._refit_work(tmp_path, data)
    trial["selected"] = {"mode": "refit"}
    with pytest.raises(ValueError, match="continued"):
        extent._refit_work(tmp_path, data)
    trial["slots"].reverse()
    with pytest.raises(ValueError, match="precede"):
        extent._refit_work(tmp_path, data)


def _row(k):
    before = dict.fromkeys(
        (
            "added_states",
            "constants",
            "terms",
            "fits",
            "calls",
            "changed",
            "gained",
            "lost",
        ),
        0,
    )
    before.update(events=1, nmse=3)
    after = before | {
        "added_states": int(k == 3),
        "terms": int(k > 1),
        "constants": k - 1,
        "nmse": k - 1,
        "fits": k,
        "calls": 2 * k,
        "changed": 1,
        "gained": 1,
    }
    arms = {key: {"counts": before} for key in ledger.ARMS}
    arms[extent.AFTER] = {
        "id": "v",
        "mode": "refit" if k == 1 else "route",
        "counts": after,
    }
    return {"group": str(k), "events": ["e"], "arms": arms}


def test_non_growing_models_get_full_refit_comparison_memory_veto_same_work():
    rows = {
        ("f", str(k)): {
            "level": k,
            "refits": (1, 2),
            "changes": [(inf, 0)],
            "packet": _row(k),
        }
        for k in (1, 2, 3)
    }
    total = extent.summarize(rows)
    assert [v["fits"] for v in total.values()] == [0, 3, 6, 6]
    assert [v["terms"] for v in total.values()] == [0, 0, 1, 2]
    assert [v["gained"] for v in total.values()] == [0, 1, 2, 3]
    assert [v["nmse"] for v in total.values()] == [3, 2, 4 / 3, 1]
    assert total["supported"]["added_states"] == 1


def test_unaccounted_growth_fails_before_credit(tmp_path):
    data = {"decisions": {extent.AFTER: {"slots": [], "selected": None}}}
    stats = {
        "arms": {extent.AFTER: "v"},
        "scores": {k: {"shapes": []} for k in (extent.BEFORE, "v")},
    }
    row = _row(3)
    assert extent.contribution(tmp_path, row, data, stats)["level"] == 3
    row["arms"][extent.AFTER]["counts"]["added_states"] = 2
    with pytest.raises(ValueError, match="model complexity"):
        extent.contribution(tmp_path, row, data, stats)
