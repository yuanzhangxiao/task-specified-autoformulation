"""Independent recovery, sealed dependencies and conservative timing decisions."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import revision_recovery as recovery
from autoformalism.staged_topology import content_hash
from scripts import assess_revision_recovery as assess
from scripts import run_revision_recovery as runner


def _inputs():
    e = SimpleNamespace(
        rows=[SimpleNamespace(trajectory_id="train_1")],
        train=[{"trajectory_id": "train_1"}],
        units=np.array([0.01]),
        start=np.array([0.0]),
        starts=[np.array([0.0]), np.array([0.1])],
        keys=["x"],
        vector=lambda p: np.array([p["x"]]),
    )
    saved = {
        "fit_data_sha256": content_hash(e.train),
        "fit_ids": ["train_1"],
        "coordinates": ["x"],
        "starts": [[0.0], [0.1]],
        "policies": {
            "protected": [
                [{"parameters": {"x": 27.0}}],
                [{"parameters": {"x": 35.0}}],
            ]
        },
    }
    prior = {"attempts": [{"retained_stage": 0}, {"retained_stage": 0}]}
    return SimpleNamespace(engine=e), saved, prior


def test_branch_local_continuation_and_scale_reset(monkeypatch):
    obj, saved, prior = _inputs()

    def stub(o, x, protect, limit):
        assert protect and limit == 2000
        assert x[0] == o.engine.units[0] == 35
        return {"terminal_matches": True}

    monkeypatch.setattr(recovery, "_bounded", stub)
    row = recovery.recover(obj, saved, prior, 1)
    assert len(row["stages"]) == 1
    assert row["stages"][0]["initial"] == [35]
    assert obj.engine.units[0] == 0.01


def test_failed_branch_shrinks_its_own_perturbation(monkeypatch):
    obj, saved, prior = _inputs()
    prior["attempts"][1]["retained_stage"] = None
    with pytest.raises(ValueError, match="incumbent"):
        recovery.recover(obj, saved, prior, 1)
    saved["policies"]["protected"][1][0]["parameters"] = None
    monkeypatch.setattr(
        recovery,
        "_bounded",
        lambda *args: {
            "parameters": None,
            "terminal_matches": False,
        },
    )
    row = recovery.recover(obj, saved, prior, 1)
    assert [s["initial"] for s in row["stages"]] == [[0.025], [0.00625]]


@pytest.mark.parametrize(
    "changed", ["starts", "fit_ids", "coordinates", "fit_data_sha256"]
)
def test_reject_changed_inputs(changed):
    obj, saved, prior = _inputs()
    saved[changed] = None
    with pytest.raises(ValueError, match="Different start"):
        recovery.recover(obj, saved, prior, 0)


def _branch(early, passed=True):
    return {
        "passed": passed,
        "timing": {"groups": {k: {"early": k in early} for k in "abcd"}},
    }


def test_require_same_early_groups_and_two_passing_starts():
    old = {"passed": True, "loss": 0.021}
    new = {"passed": True, "loss": 0.02, "reliable": True}
    pair = [_branch("abc"), _branch("abcd")]
    assert assess.decision(old, new, pair)["persistent_early"]
    for second in [_branch("acd"), _branch("abc", False)]:
        assert not assess.decision(old, new, [pair[0], second])["persistent_early"]
    for changes in [{"loss": 0.022}, {"passed": False}, {"reliable": False}]:
        result = assess.decision(old, new | changes, pair)
        assert not result["persistent_early"]
        if "reliable" not in changes:
            assert result["selected"] == "prior"
    bad = deepcopy(pair)
    bad[0]["timing"]["groups"].pop("a")
    with pytest.raises(ValueError, match="observed"):
        assess.decision(old, new, bad)


def test_check_prior_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.search, "ROOT", tmp_path)
    receipt = sealed_write(
        tmp_path / "fits" / "a.json",
        {
            "upstream": content_hash(["abc", "a"]),
            "result": {"passed": True},
        },
    )
    manifest = {"plan": "abc", "fits": {"a": receipt["artifact_sha256"]}}
    assert runner._record("fits", "a", manifest) == {"passed": True}
    with pytest.raises(ValueError, match="source checkpoint"):
        runner._record("fits", "a", manifest | {"plan": "xyz"})
