"""Only training histories, including auxiliary changes, enter model attribution."""

import numpy as np
import pytest

from scripts.graph_release import example, research
from scripts.graph_release import response_audit as a


def test_attribution_with_a_product_and_an_unusable_hybrid():
    def row(i, u, w, start=2):
        return {
            "trajectory_id": str(i),
            "time": [0.0, 1.0],
            "inputs": {"x": [0.0, u]},
            "auxiliaries": {"v": [0.0, w]},
            "covariates": {},
            "targets": {"y": [start, start + u * w]},
        }

    def response(r):
        assert "targets" not in r
        return {"y": 2 + np.array(r["inputs"]["x"]) * r["auxiliaries"]["v"]}

    rows = [row(0, 1, 2), row(1, 2, 3), row(2, 20, 30, 8)]
    (example0,) = a.select(rows)
    assert example0["pairs"] == 1
    lookup = {x["trajectory_id"]: x for x in rows}
    result = a.decompose(example0, lookup, response)
    assert result["changed_auxiliaries"] == ["v"]
    assert result["gap"] == 4.0 and result["input_contribution"] == [0.0, 2.5]
    assert result["auxiliaries_contribution"] == [0.0, 1.5]

    def guarded(r):
        if r["inputs"]["x"][-1] == r["auxiliaries"]["v"][-1]:
            raise ValueError("Out of domain")
        return response(r)

    result = a.decompose(example0, lookup, guarded)
    assert result["status"] == "hybrid_outside_forecast_domain" and "forecast" in result


def test_audit_replays_from_exact_packet_only(tmp_path):
    example.make(tmp_path)
    research.fit(tmp_path / "train", tmp_path / "public")
    export = tmp_path / "train" / "fit" / "export.json"

    def replay():
        return a.run(tmp_path / "outputs", tmp_path / "public", export)

    result = replay()
    assert result == replay()
    (row,) = result["examples"]
    assert row["pairs"] == 15 and row["forecast"] == row["input_contribution"]
    with pytest.raises(ValueError, match="training packet"):
        a.run(tmp_path / "outputs", tmp_path / "forbidden", export)
