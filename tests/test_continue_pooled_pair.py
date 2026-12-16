"""Resume the two actual ordinary checkpoints and preserve all diagnostics."""

import pytest

from scripts import continue_pooled_pair as cli
from scripts import run_candidate_recovery as original
from tests.test_candidate_recovery import _source


def test_pooled_pair_replay_and_lineage(tmp_path, monkeypatch):
    source, previous, root = [tmp_path / n for n in ("input", "previous", "pair")]
    _source(source)
    monkeypatch.setattr(cli.api.affine, "_partition", lambda e: None)
    monkeypatch.setattr(cli.api, "POOLED", (2,))
    original.run(previous, source, 1)
    report = cli.run(source, previous, "demo-00", root, 1)
    assert report["diagnostic_only"] and report["training_only"]
    assert report["checks"]["numerical_agreement"]
    assert [a["stage"] for a in report["attempts"]] == ["pooled", "pooled"]
    assert len({a["seed_hash"] for a in report["attempts"]}) == 2
    monkeypatch.setattr(
        cli.search, "recover", lambda *args, **kwargs: pytest.fail("retried sealed fit")
    )
    assert cli.run(source, previous, "demo-00", root, 1) == report
    receipt = previous / "demo-00.json"
    receipt.write_text(receipt.read_text().replace("budget", "unknown"))
    with pytest.raises(ValueError):
        cli.run(source, previous, "demo-00", root, 1)


def test_reject_changed_workflow_and_conflicting_path(tmp_path):
    source, previous = tmp_path / "input", tmp_path / "previous"
    _source(source)
    original.run(previous, source, 1)
    with pytest.raises(ValueError):
        cli.run(source, previous, "demo-00", tmp_path / "new", 1)
    with pytest.raises(ValueError, match="Separate"):
        cli.run(source, previous, "demo-00", source, 1)
