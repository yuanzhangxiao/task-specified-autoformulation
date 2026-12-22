"""Only an accepted further edit may spend another forecast and earn credit."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.feature_revision import further as fx
from tests.test_protected_rehearsal_nominate import example


def test_accumulate_dimensions_keep_counts_paired_to_original():
    prior = {"terms": 1, "added_states": 0, "constants": 1, "gained": 2, "events": 3}
    later = dict(prior, added_states=1, constants=2, gained=1, lost=3)
    assert fx._replace(prior, later) == dict(later, terms=2, constants=3)
    with pytest.raises(ValueError, match="incremental"):
        fx._replace(prior, dict(later, events=4))
    with pytest.raises(ValueError, match="incremental"):
        fx._replace(prior, dict(later, terms=2))


def test_only_accepted_edit_after_unchanged_second_fit():
    packet = {"arms": {"second": "one"}}
    prior = {"artifact_sha256": "sha", "first": "one", "following": None}
    data = {
        "outcome": "edit",
        "receipts": {"t": "123"},
        "extra": ["t"],
        "model": {"rule": 9},
        "winner": {"rule": 9},
        "reasons": [],
        "source": "sha",
    }
    fx._verify(packet, prior, data)
    with pytest.raises(ValueError, match="predecessor"):
        fx._verify(packet, dict(prior, following={}), data)
    with pytest.raises(ValueError, match="unaccepted"):
        fx._verify(packet, prior, dict(data, reasons=["rejected"]))
    with pytest.raises(ValueError, match="Unverified"):
        fx._verify(packet, prior, dict(data, extra=[]))


def test_fresh_forecast_reproduces_reference_before_scoring(tmp_path, monkeypatch):
    study, *_ = example()
    r = study.rows[0]
    schedule = inputs(r)
    sealed_write(tmp_path / "x" / "selection.json", {"scales": study.scales})
    perfect = {
        "predicted": r["targets"],
        "design": content_hash(schedule),
        "fallback": False,
    }
    flat = perfect | {"predicted": {"height": [0.0] * len(r["time"])}}
    baseline = fx.a.assess([r], [flat], study.scales, ["height"])
    packet = {
        "targets": ["height"],
        "rows": [r["trajectory_id"]],
        "scores": {"incumbent": baseline, "one": baseline.copy()},
        "arms": {"second": "one"},
        "public": "x",
        "scales": study.scales,
    }

    def issue(directory, ref, choices, rows, out, pin):
        assert rows == [schedule] and "targets" not in rows[0]
        return {"incumbent": [flat], "prior": [flat], "further": [perfect]}

    monkeypatch.setattr(fx.a, "_issue", issue)
    v = {"graph": {}, "rule": {}}
    args = (tmp_path, packet, study.rows, v, v, tmp_path / "issued", "pin")
    replay = fx._replay(*args)
    assert replay["additional"]["gained"]
    assert replay["scores"]["nmse"] == 0
    packet["scores"]["one"]["digest"] = "wrong"
    with pytest.raises(ValueError, match="Reference forecast"):
        fx._replay(*args)
