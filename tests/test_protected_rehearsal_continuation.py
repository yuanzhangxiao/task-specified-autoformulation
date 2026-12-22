"""The secondary rule may change the starting point, never the recovery checks."""

import pytest

from scripts.graph_release import locks
from scripts.protected_rehearsal import alignment, continuation, run, search
from tests.test_protected_rehearsal_audit import solved


@pytest.mark.parametrize("kind", ["direct", "lag"])
def test_repeat_recovers_and_resumes_from_checked_input(tmp_path, monkeypatch, kind):
    folder, alt = tmp_path / "primary", tmp_path / "secondary"
    folder.mkdir()
    alt.mkdir()
    record, _, _, study, _, _, proof = solved(folder, monkeypatch, kind)
    record = locks.plain(record | {"receipts": run.receipts(folder)})
    refs = alignment._anchors(folder, record)
    job = search.Search(study, alt, "branch", record["grid"])
    repeat = continuation.repeat(job, proof, record, refs)
    assert repeat["recovery"]["outcome"] == "graph_repaired"
    assert repeat["rule"]["route"]["kind"] == kind
    assert repeat["metrics"]["agreement_sd"] < 1e-5
    assert repeat["effort"] == record["effort"]
    assert repeat["rule"]["choice"] == record["stages"]["final"]["id"]
    logs = run.receipts(alt)
    assert locks.plain(repeat) == locks.plain(
        continuation.repeat(job, proof, record, refs)
    )
    assert logs == run.receipts(alt)
    initial, name = continuation.pick(folder, record)
    assert not initial and name == record["stages"]["simple"]["id"]
    assert continuation.pick(folder, {"status": "unchanged"}) == ([], None)
