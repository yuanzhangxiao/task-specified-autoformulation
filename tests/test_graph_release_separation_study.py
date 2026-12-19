"""Check the matched numerical experiment on feasible and infeasible controls."""

import pytest

from scripts.graph_release import separation_study as s


def test_exact_separation_does_not_change_eligibility():
    with pytest.raises(ValueError):
        s.generate("unknown", 1)
    for i in (0, 3):
        out = s.compare("isolated", i)
        assert (out["proofs"]["cost"] is None) == (i == 3)
        assert out["proofs"]["fits"] < out["unpruned"]["fits"]
        assert s.summarize([out])["proofs"]["complete"] == 1
