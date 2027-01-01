"""The training-only usage summary cannot claim work or gains from missing fits."""

import pytest

from scripts.discovery_llm import protocol as p
from scripts.information_revision import account, activity, upstream
from tests.test_scratch_transfer_registry import prepare, write_manifest


def test_evidence_census_and_corruption(tmp_path):
    source, work, review, target = (
        tmp_path / k for k in ("public", "work", "audit", "counts.json")
    )
    manifest = write_manifest(source, prepare(source))
    saved = upstream.run(source, manifest, work)
    pin = account.run(source, work, saved["digest"], review)
    seal = activity.run(review, pin, target)
    assert seal == activity.run(review, pin, target, verify=True)
    x = p.load(target, seal)
    assert x["execution"]["jobs"] == 1 and x["execution"]["initial_new_calls"] > 0
    assert x["by_policy"]["reference"]["primary"] == 1
    entry = p.load(review / "cases/box/s0.json")
    entry["initial"]["pools"]["unchanged"]["starts"] += 2
    with pytest.raises(ValueError, match="vacancy"):
        activity.summarize([entry])
    with pytest.raises(ValueError, match=r"Assignment|digest"):
        activity.run(review, "0" * 64, target, verify=True)


def test_precision_separate_from_use():
    slot = {
        "original": False,
        "link": {
            "carrier": "z1",
            "source": "u1",
            "target": "y1",
            "receiver": "z1",
            "timing": "memory",
            "mode": "relay",
            "replaced": [],
        },
        "work": {"calls": 108, "audits": 1},
        "progress": None,
        "method": {
            "held": ["y2"],
            "paired": False,
            "convergence": "unresolved",
            "at_bounds": [],
        },
        "checks": [
            {
                "precision": [[2, []]],
                "issues": [],
                "admitted": False,
                "reasons": ["inactive_input"],
                "removal": [{"passed": False, "loss_change": None}],
            }
        ],
    }
    x = activity.slot_counts(slot)
    assert x["isolated_solve"] == 1 and x["via_simulated_carrier"] == 1
    assert x["cleared_after_refinement"] == 1 and x["qualified_after_refinement"] == 0
    assert x["ablation_unavailable"] == 1 and x["positive_ablation"] == 0
    with pytest.raises(ValueError, match="endpoint"):
        activity.slot_counts(slot | {"checks": []})
