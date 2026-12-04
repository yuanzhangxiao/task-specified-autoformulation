"""Exercise the complete finite revision rehearsal on an anonymous train-only packet."""

import numpy as np
import pytest

from autoformalism.benchmarks.audited_release import seal
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_finite_shape_revision as run


def _packet(path, interpolation="continuous piecewise-linear"):
    """Sixteen signed schedules have the same initial target and different responses."""
    text = (
        f"The supplied signals are {interpolation}.\n"
        "- y(t): response [unit: A]\n- u(t): forcing [unit: B]\n"
    )
    rows = []
    t = np.arange(13, dtype=float) / 4
    for i in range(16):
        amplitude = (-1) ** (i // 2) * (1 + i / 20)
        u = amplitude * (1 + 0.15 * np.sin((1 + i % 3) * t))
        y = np.r_[0.0, np.cumsum((u[1:] + u[:-1]) * np.diff(t) / 2)]
        rows.append(
            {
                "trajectory_id": f"train_{i:03d}",
                "time": t.tolist(),
                "targets": {"y": y.tolist()},
                "external_inputs": {"u": u.tolist()},
                "auxiliaries": {},
            }
        )
    seal(path / "train.json", {"name": "train", "rows": rows})
    seal(
        path / "specification.json",
        {
            "targets": ["y"],
            "external_inputs": ["u"],
            "auxiliaries": [],
            "public_prompt": text,
        },
    )
    (path / "proposer_prompt.txt").write_text(text)
    return path


def test_verified_search_synthetic_packet_and_resume(tmp_path, monkeypatch):
    packet = _packet(tmp_path / "packet")
    root = tmp_path / "work"
    result = run.experiment(root, packet, verify=True)
    plan = sealed_read(root / "plan.json")
    oracle = sealed_read(root / "oracle.json")
    assert {"affine_direction_certificate.py", "ordered_driver_certificate.py"} <= plan[
        "files"
    ].keys()
    assert result["plan"] == plan["artifact_sha256"] == oracle["plan"]
    assert set(plan["fit"]).isdisjoint(plan["selection"] + plan["confirmation"])
    assert set(plan["selection"]).isdisjoint(plan["confirmation"])
    assert [len(plan[k]) for k in ("fit", "selection", "confirmation")] == [8, 4, 4]
    assert oracle["all_winners_match"]
    assert oracle["checked_tiers"] == list(run.TIERS)
    assert oracle["excluded_fits"]["finite_endpoint_over_limit"] > 0
    widest = result["qualification"][run.TIERS[-1]]
    assert widest["statuses"]["prefit_excluded"] > 0
    assert widest["statuses"]["endpoint_admitted"] > 0
    assert sum(widest["statuses"].values()) == widest["unique"]
    assert all(row["certified"] for row in result["selection"].values())
    assert all(
        row["evaluations"] <= row["exhaustive_evaluations"]
        for row in result["selection"].values()
    )
    for panel in result["confirmation"].values():
        assert sorted(panel["events"]) == sorted(plan["confirmation"])
        assert panel["mean_nmse"] < 1e-8

    def repeated(*_args, **_kwargs):
        pytest.fail("resume attempted an already checkpointed fit")

    monkeypatch.setattr(run.scalar, "search", repeated)
    monkeypatch.setattr(run, "fit_endpoint", repeated)
    assert run.experiment(root, packet, verify=True) == result


def test_reject_missing_interpolation_assumption_before_any_fit(tmp_path):
    root = tmp_path / "work"
    public = _packet(tmp_path / "packet", interpolation="piecewise constant")
    with pytest.raises(ValueError, match="continuous piecewise-linear"):
        run.experiment(root, public)
    assert not (root / "parent.json").exists()


def test_nonfinite_nmse_is_a_forecast_failure(monkeypatch):
    row = {"time": [0, 1, 2], "targets": {"y": [1, 2, 1]}}
    monkeypatch.setattr(run, "forecast", lambda *_: np.array([1.0, 1e200, 1.0]))
    result = run.score_event("scalar", {}, row, "y", 1.0)
    assert set(result) == {"error"}
    assert "overflow" in result["error"].lower()


def test_missing_parent_confirmation_score_preserves_child_score():
    scores = {
        "train_003": {"features": {"excursion": True}, "nmse": 0.5},
        "train_007": {"features": {"excursion": False}, "nmse": 0.25},
    }
    base = {"train_003": {"error": "nonfinite"}, "train_007": scores["train_003"]}
    result = run.panel_summary(scores, base)
    assert result["mean_nmse"] == 0.375
    assert result["failed_features"] == 1
    assert result["lost_parent_passes"] == [["train_007", "excursion"]]
    assert result["parent_comparison_unavailable"] == ["train_003"]


@pytest.mark.parametrize(
    ("failed", "stage"), [("train_000", "fitting"), ("train_001", "selection")]
)
def test_parent_failure_identifies_stage_and_event(
    tmp_path, monkeypatch, failed, stage
):
    original = run.score_event

    def scored(kind, model, row, target, scale):
        if row["id"] == failed:
            return {"error": "numeric failure"}
        return original(kind, model, row, target, scale)

    monkeypatch.setattr(run, "score_event", scored)
    with pytest.raises(
        ValueError, match=f"Parent {stage} scoring failed on {failed}: numeric failure"
    ):
        run.experiment(tmp_path / "work", _packet(tmp_path / "packet"))
