"""Serial robustness analysis can resume from individual cells."""

import pytest

from scripts.graph_release import stress


def test_noise_stress_uses_same_cases_and_seeds(tmp_path):
    d = stress.run(tmp_path, 12)
    assert d == stress.run(tmp_path, 12)
    with pytest.raises(ValueError, match="frozen"):
        stress.run(tmp_path, 11)
    for name, row in d["results"].items():
        assert row["false_exclusion"]["n"] == (0 if name == "omitted" else 12)
        assert row["seed"] == 10000 + stress.mc.SCENARIOS.index(name)
