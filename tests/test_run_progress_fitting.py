"""Coverage, record binding and exact accounting of the paired numerical pilot."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_progress_fitting as pilot
from tests.test_run_parent_breadth import _packet


def _archive(root, monkeypatch):
    study = pilot.panel.search.study
    monkeypatch.setattr(study, "TASKS", ("toy",))
    monkeypatch.setitem(study.POLICY, "folds", 1)
    labels = ["toy/fold-0", "toy/full"]
    events = [r["trajectory_id"] for r in _packet()["train"]]
    source = {
        "labels": labels,
        "events": {labels[0]: events[:2], labels[1]: events},
        "splits": {labels[0]: events[2:], labels[1]: []},
    }
    policy = pilot.panel.experiment.POLICY
    plan = sealed_write(root / "plan.json", {"source": source, "policy": policy})
    pin = plan["artifact_sha256"]
    choices = {}
    for label in labels:
        here = root / label
        packet = _packet(2)
        second = packet["pool"][1]
        spec = second["variants"][0]["spec"]
        spec["formula"]["equations"]["y"] = "2*a*d+b*u+c*v"
        second.update(pilot.panel.search.audit._identify(spec))
        packet["previous"][1] = second["exact"]
        if label == labels[0]:
            packet["train"].pop()
            packet["blockers"] = {"u": "unexcited"}
            for row in packet["pool"]:
                row["variants"] = []
        data = packet["data"] = {
            "events": source["events"][label],
            "omitted": source["splits"][label],
            "fold_sha256": content_hash(packet["train"]),
        }
        key = content_hash([pin, label, data])
        sealed_write(here / "pool.json", {"upstream": key, "result": packet})
        link = content_hash([key, packet])
        arms = {
            w: pilot.panel.search._arm(
                here, link, packet, int(w), policy["budget"], False
            )[0]
            for w in pilot.WIDTHS
        }
        record = sealed_write(
            here / "summary.json",
            {
                "label": label,
                "plan": pin,
                "packet": link,
                "archived": None if packet["blockers"] else packet["previous"],
                "blockers": packet["blockers"],
                "arms": arms,
            },
        )
        choices[label] = record["artifact_sha256"]
    sealed_write(root / "locked.json", {"plan": pin, "choices": choices})


def test_paired_pilot_retains_blockers_verifies_controls_and_resumes(
    tmp_path, monkeypatch
):
    root, out = tmp_path / "source", tmp_path / "pilot"
    _archive(root, monkeypatch)
    result = pilot.run(root, out, 1)
    assert result["training_only"]
    assert result["unsupported"] == {"toy/fold-0": {"u": "unexcited"}}
    assert [result["aggregate"][w]["pairs"] for w in pilot.WIDTHS] == [2, 1, 1]
    assert result["aggregate"]["2"]["fixed"]["eligible"] == 2
    for row in result["results"]:
        assert row["progress"]["numerical_agreement"]
        assert row["progress"]["calls"] <= row["cap"]
        assert "progress" in row["progress"]
    monkeypatch.setattr(
        pilot.gates.fitting, "fit_candidate", lambda *a, **kw: pytest.fail("reran fit")
    )
    assert result == pilot.run(root, out, 1) == sealed_read(out / "summary.json")
    prior, lock = pilot._cohort(root)
    pairs, _ = pilot._pairs(root, prior, lock)
    pair = pairs[0]
    pair[-1]["calls"] += 1
    with pytest.raises(ValueError, match="Fixed control"):
        pilot._one((out, result["plan"], pair, "fixed"))
    prior["splits"]["toy/full"] = ["train_0"]
    with pytest.raises(ValueError, match="Changed fitting subset"):
        pilot._pairs(root, prior, lock)


def test_retry_billed_even_when_declined_and_independent_limits_enforced(tmp_path):
    packet = _packet()
    spec = packet["pool"][0]["variants"][0]["spec"]
    row = pilot.gates.deep(tmp_path, packet, spec, 48, "test")
    assert row["retry_calls"] > 0
    assert not pilot._verify(tmp_path, row, 48)
    with pytest.raises(ValueError, match="budget"):
        pilot._verify(tmp_path, row | {"retry_calls": 0}, 48)
    with pytest.raises(ValueError, match="budget"):
        pilot._verify(tmp_path, row | {"cap": 12}, 12)
    with pytest.raises(ValueError, match="Separate"):
        pilot.run(tmp_path, tmp_path / "out")
    with pytest.raises(ValueError, match="workers"):
        pilot.run(tmp_path / "source", tmp_path / "out", workers=0)
