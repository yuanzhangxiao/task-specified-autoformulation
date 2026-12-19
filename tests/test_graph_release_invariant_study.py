"""The paired comparison must consume exactly the earlier evidence draws."""

import pytest

from scripts.graph_release import invariant_study as s


def test_compare_sealed_fits_without_writing_source(tmp_path):
    key = "moderate"
    seed = 7
    draws = 12
    parent = "registered"
    source = tmp_path / "source"

    def prepare():
        return s.ps._run(source, s.ps.CASES[key], seed, draws)

    s.locks.stage(source, "metrics", s.content_hash([parent, key, seed]), prepare)
    before = s._digest(source)
    value = s._run(source, parent, key, seed, draws)
    assert s._digest(source) == before
    assert 0 <= value["pairs_at_ban"] <= 6
    assert value == s._run(source, parent, key, seed, draws)
    assert s._summary([value])["paired"]["ever_false"]["across_fit_se"] is None
    with pytest.raises(ValueError, match="Unmatched"):
        s._run(source, "incorrect", key, seed, draws)
