"""Check that omission precedes construction and survives a restart."""

import pytest

from scripts.feature_revision import folds
from scripts.graph_release import release
from tests.test_phase_c_run_cohort import packet


def test_crossfit_is_physical_and_complete(tmp_path):
    public = tmp_path / "original"
    public.mkdir()
    source = packet(public / "arbitrary")
    text, rows = release.packet(source)
    dest = tmp_path / "work"
    first = folds.prepare(public, dest)
    assert first == folds.prepare(public, dest)
    combined = []
    for fold in folds.FOLDS:
        subset = dest / fold / "inputs" / source.name
        prompt, samples = release.packet(subset)
        assert prompt == text
        omitted = first["tasks"][source.name][fold]["omit"]
        assert samples == [r for r in rows if r["trajectory_id"] not in omitted]
        combined.extend(omitted)
        assert {p.name for p in subset.iterdir()} == {
            "train.json",
            "proposer_prompt.txt",
        }
    assert sorted(combined) == sorted(r["trajectory_id"] for r in rows)
    (subset / "train.json").write_text("changed")
    with pytest.raises(ValueError, match="materialized"):
        folds.prepare(public, dest)
    assert release.packet(source) == (text, rows)
    with pytest.raises(ValueError, match="separate"):
        folds.prepare(public, source)
