"""Only toy numerical schedules. Test evaluation is never invoked in pytest."""

import pytest

from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation.requests import separate
from scripts.official_test import deploy
from tests.test_formal_evaluation import _study


def test_worker_has_only_allowlisted_files(tmp_path):
    source = tmp_path / "a"
    source.write_text("ok")
    out = tmp_path / "worker"
    entries = {"one/input": source}
    deploy.install(out, entries)
    deploy.install(out, entries)
    assert (out / "one/input").read_text() == "ok"
    with pytest.raises(ValueError):
        deploy.install(out, {**entries, "../bad": source})
    source.write_text("x")
    with pytest.raises(ValueError, match="Changed deployment"):
        deploy.install(out, entries)
    (out / "outcomes.json").write_text("x")
    with pytest.raises(ValueError, match="Unexpected member"):
        deploy.install(out, entries)


def test_reject_wrong_split_and_short_roster():
    m, rows = _study()
    d = {"events_per_variant": len(rows)}

    def batch(name, events):
        r = separate(m, name, {"example": events})[0]
        return dict(r, artifact_sha256=content_hash(r))

    deploy.check_batch(d, m, batch("test", rows))
    with pytest.raises(ValueError, match="complete test"):
        deploy.check_batch(d, m, batch("val", rows))
    with pytest.raises(ValueError, match="complete test"):
        deploy.check_batch(d, m, batch("test", rows[:-1]))
