"""The first stage must preserve all scientific decisions, including refusals."""

import pytest

from scripts.forecast_all import prepare
from scripts.graph_release import example, release


@pytest.mark.parametrize(
    "folder,action", [("public", "no_compatible_editor"), ("forbidden", "abstained")]
)
def test_regenerate_for_scoring(tmp_path, folder, action):
    toy = tmp_path / "toy"
    example.make(toy)
    text, rows = release.packet(toy / folder)
    work = tmp_path / "work"
    receipt = prepare.fit_one(work, text, rows)
    assert receipt["action"] == action
    assert prepare.fit_one(work, text, rows) == receipt
    p, r, record, report = prepare.source(work, receipt["artifact_sha256"])
    assert (p, r) == (text, rows)
    assert record == receipt
    assert report["route"] == record["registered_route"]
    with pytest.raises(ValueError, match="Unmatched"):
        prepare.source(work, "x")
    with pytest.raises(ValueError, match="separate"):
        prepare.prepare(toy / folder / "bad", [toy / folder])
