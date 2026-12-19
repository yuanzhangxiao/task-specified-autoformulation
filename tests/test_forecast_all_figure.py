"""Plotting reports the actual denominator including undefined metrics."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.forecast_all import figure


def test_figure_overlaps_only_by_documented_group(tmp_path):
    data = [
        {"prior_route": route, "cause": why, "nmse": {"primary": error}}
        for route, why, error in [
            ("warning", "issued", 0.0),
            ("abstain", "missing_signal", 10.0),
            ("abstain", "missing_signal", None),
            ("abstain", "failed", 0.51),
        ]
    ]
    groups = figure._rows(data)
    assert [len(g[1]) for g in groups] == [1, 3, 1, 2]
    result = tmp_path / "scores"
    result.mkdir()
    receipt = sealed_write(result / "ledger.json", {"events": data})
    sealed_write(result / "summary.json", {"ledger": receipt["artifact_sha256"]})
    out = tmp_path / "plot"
    path = figure.render(out, result)
    assert path.read_bytes().startswith(b"\x89PNG")
    assert figure.render(out, result) == path
    path.write_bytes(b"superseded")
    with pytest.raises(ValueError, match="differs"):
        figure.render(out, result)
