"""Recompute mixtures without fitting and keep the main decision independent."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import check_minimum_repair_parameter_segment as sensitivity
from scripts import run_minimum_cost_repairs as base_run
from tests.test_run_minimum_cost_repairs import public_packet


def test_interpolate_coefficients_only_and_reject_changed_semantics():
    basis = [{"kind": "constant", "channels": []}, {"kind": "level", "channels": ["u"]}]
    left = {"target": "y", "terms": [t | {"coefficient": 0.0} for t in basis]}
    right = {"target": "y", "terms": [t | {"coefficient": 8.0} for t in basis]}
    for j, m in sensitivity.mixes(left, right, basis, "y"):
        assert [v["coefficient"] for v in m["terms"]] == [j, j]
        assert [v["channels"] for v in m["terms"]] == [[], ["u"]]
    for bad in [right | {"target": "v"}, right | {"terms": right["terms"][::-1]}]:
        with pytest.raises(ValueError, match="ordered"):
            list(sensitivity.mixes(left, bad, basis, "y"))


def test_segments_use_only_f_and_s_and_resume(tmp_path, monkeypatch):
    public = public_packet(tmp_path)
    base, root = tmp_path / "primary", tmp_path / "sensitivity"
    base_run.experiment(base, public, radius=2, verify=True)
    digest = sealed_read(base / "decision.json")["artifact_sha256"]
    plan = sealed_read(base / "plan.json")
    seen = set()
    score = sensitivity.fixed.score_event

    def allowed(kind, model, event, target, scale):
        assert event["id"] not in plan["confirmation"]
        seen.add(event["id"])
        return score(kind, model, event, target, scale)

    monkeypatch.setattr(sensitivity.fixed, "score_event", allowed)

    def forbid(*_args, **_kwargs):
        pytest.fail("unexpected optimizer or re-evaluation")

    monkeypatch.setattr(base_run.extension, "fit", forbid)
    monkeypatch.setattr(base_run.fixed.scalar, "refit", forbid)
    summary = sensitivity.analyze(root, base, public, verify=True)
    assert seen == set(plan["fit"] + plan["selection"])
    assert (
        summary["counts"]["scored_points"] == 7 * summary["counts"]["scored_supports"]
    )
    assert summary["strict"]["minimum_cost"] == summary["adequacy"]["minimum_cost"] == 0
    assert summary["optimizer_calls"] == 0
    assert sealed_read(base / "decision.json")["artifact_sha256"] == digest
    monkeypatch.setattr(sensitivity.fixed, "score_event", forbid)
    assert sensitivity.analyze(root, base, public) == summary
    with (public / "train.json").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match=r"differs: train\.json"):
        sensitivity.analyze(root, base, public)
