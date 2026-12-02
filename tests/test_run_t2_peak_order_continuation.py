"""Peak ordering, membership and post-primary exploratory gating."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_peak_order_continuation as runner


def test_peak_contrast_uses_measured_peak_times_and_signed_order():
    t, obs, sim = [0, 1, 2, 3], [0, 3, 0, 2], [0, 1, 100, 2]
    contrast = runner.peak_contrast(t, obs, sim, [1, 3])
    assert contrast == {
        "times": [1, 3],
        "observed": 1,
        "forecast": -1,
        "same_order": False,
    }
    for times in ([2, 1], [1, 4], [1, 1], [0.5, 2], []):
        with pytest.raises(ValueError, match="measured peak"):
            runner.peak_contrast(t, obs, sim, times)


def test_exploratory_plan_binds_original_code_and_cohorts(tmp_path, monkeypatch):
    rows = {f"train_{i:03d}": {} for i in range(16)}
    panels = runner.primary.prior.panels(set(rows))
    p = sealed_write(
        tmp_path / "plan.json",
        {
            "panels": panels,
            "training_sha256": runner.content_sha256(rows),
            "code": {"runner": "original"},
            "selection": "original policy",
        },
    )
    sealed_write(
        tmp_path / "choices.json",
        {
            "plan": p["artifact_sha256"],
            "decisions": dict.fromkeys(panels, "id"),
        },
    )
    monkeypatch.setattr(
        runner.primary, "_code_identity", lambda: {"runner": "original"}
    )
    assert runner.plan_for(tmp_path, rows)["selection"] == "original policy"
    monkeypatch.setattr(runner.primary, "_code_identity", lambda: {"runner": "changed"})
    with pytest.raises(ValueError, match="Primary plan"):
        runner.plan_for(tmp_path, rows)


def test_decisions_locked_before_scoring_all_three_policies(tmp_path, monkeypatch):
    rows = {f"train_{i:03d}": {} for i in range(16)}
    panels = runner.primary.prior.panels(set(rows))
    monkeypatch.setattr(runner.primary.prior.base, "load_rows", lambda: rows)
    monkeypatch.setattr(runner, "plan_for", lambda *args: {"panels": panels})
    calls = []

    def fake_fit(fold, **kwargs):
        calls.append(fold)
        return dict.fromkeys(runner.POLICIES), sealed_write(
            tmp_path / "decisions" / f"{fold}.json",
            {"fold": fold},
        )

    def assess(root, role, results, lock, rows):
        calls.append(role)
        assert (
            lock["artifact_sha256"]
            == sealed_read(root / "choices.json")["artifact_sha256"]
        )
        assert set(lock["decisions"]) == set(results) == set(panels)
        return {}

    monkeypatch.setattr(runner, "fit_panel", fake_fit)
    monkeypatch.setattr(runner.primary, "assess", assess)
    monkeypatch.setattr(runner, "contrasts", lambda *args: {})
    summary = runner.run(tmp_path, workers=1)
    assert calls == [*panels, *runner.POLICIES]
    assert not summary["official_validation_accessed"] and not summary["test_accessed"]
