"""The portable reader uses the standard library without fitting anything."""

import json

import numpy as np
import pytest

from scripts.constructed_assessment import (
    archive,
    exhibits,
    outcomes,
    report,
    task,
    trial,
    verify,
)
from tests.test_constructed_task import packet


def test_reconstruct_solely_from_locked_gains_and_disjoint_pairs():
    public = packet()
    cfg = task.settings()
    case = task.prepare(public, cfg)
    law = trial.issue(case, cfg)
    for m in law.menus["graph"]:
        reconstructed = exhibits.response(case, m.record())[:, 1:] - case.start
        assert reconstructed.ravel() == pytest.approx(m.law.mu * case.d.sd)
    pairs = exhibits.events(case.d.b, case.d.query)
    assert len(pairs) == 4
    with pytest.raises(ValueError):
        exhibits.events(case.d.b[:3], case.d.query)


def test_standalone_interval_agrees_with_cluster_formula():
    y = np.array([0, 1, 2, 2, 1, 2])
    x = np.array([1, 1, 2, 0, 0, 1])
    c = np.array([2, 0, 0, 2, 1, 1])
    groups = list("aabbcd")
    interval = verify.paired(
        [int(i) for i in np.minimum(y, x) - np.minimum(y, c)], groups
    )
    assert interval == pytest.approx(outcomes.contrast(y, x, c, groups)["interval"])


def test_embedded_labels_cannot_break_out_of_data():
    body = report.dashboard(
        {"methods": {}}, [{"tag": "</script><script>oops</script>"}]
    )
    assert b"</script><script>oops" not in body
    assert b"\\u003c/script\\u003e" in body
    assert b"__DATA__" not in body and b"__INTERFACE__" not in body
    assert b"<script src" not in body


def test_identical_archive_and_reject_unrecognized_identity(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"other": "fake"}))
    a = archive.build({verify.RECEIPTS: p})
    assert a == archive.build({verify.RECEIPTS: p})
    dest = tmp_path / "partial.zip"
    dest.write_bytes(a)
    with pytest.raises(ValueError, match="commitment"):
        verify.verify(dest)
