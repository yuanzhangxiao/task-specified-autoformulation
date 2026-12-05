"""Training-only integration checks for the shortlist and its finite-grid reference."""

import shutil
from itertools import product

import pytest

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_memory_shape_shortlist as run
from scripts import run_turn_constrained_memory as prior
from tests import test_run_turn_constrained_memory as synthetic
from tests.test_run_turn_constrained_memory import inputs, no_optimizer


def source_receipts(root, **kwargs):
    """Build both prior studies and remove their confirmation products."""
    public, upstream = inputs(root, **kwargs)
    source = root / "profile-source"
    prior.experiment(source, public, upstream)
    (source / "summary.json").unlink()
    return public, source, upstream


def test_three_shortlists_matched_to_complete_grid_and_optimizer_free_replay(
    tmp_path, monkeypatch
):
    public, source, upstream = source_receipts(tmp_path)
    root = tmp_path / "study"
    score = run.prior.assess
    measured = set()

    def after_seal(model, rows, target, scale):
        events = {item["id"] for item in rows}
        if "train_001" in events:
            assert (root / "shortlists.json").is_file()
            measured.add("selection")
        if "train_003" in events:
            assert (root / "choice.json").is_file()
            assert (root / "grid-audit.json").is_file()
            measured.add("confirmation")
        return score(model, rows, target, scale)

    monkeypatch.setattr(run.prior, "assess", after_seal)
    result = run.experiment(root, public, source, upstream)
    assert result["status"] == "complete"
    assert measured == {"selection", "confirmation"}
    assert result["families"]
    for family in result["families"].values():
        for arm in prior.ARMS:
            shortlist = family["arms"][arm]
            assert len(shortlist["shape"]) == len(shortlist["loss_only"]) <= 3
            assert shortlist["single"] == shortlist["shape"][:1]
            assert shortlist["single"] == shortlist["loss_only"][:1]
    for arm, policies in result["policies"].items():
        assert policies.keys() == {"single", "shape", "loss_only", "full", "safe"}
        assert set(policies["single"]["profile_ids"]) <= set(
            policies["shape"]["profile_ids"]
        )
        assert (
            policies["shape"]["selection_events"]
            == policies["loss_only"]["selection_events"]
        )
        assert result["audit"][arm]["safe_matches_full"]
        for field in ("strict", "improvements", "selected", "reason"):
            assert policies["full"][field] == policies["safe"][field]
    monkeypatch.setattr(prior.profile, "_fit_cell", no_optimizer)
    assert run.experiment(root, public, source, upstream, replay=True) == result
    assert sealed_read(root / "replay.json")["optimizer_calls"] == 0
    next((root / "profiles").glob("*.json")).unlink()
    with pytest.raises(ValueError, match="requires the saved profile coefficients"):
        run.experiment(root, public, source, upstream, replay=True)


def test_counterfactual_selection_and_confirmation_outcomes(tmp_path, monkeypatch):
    def compare(name, shift):
        stage = tmp_path / name
        public, source, upstream = source_receipts(stage, confirmation_shift=shift)
        return run.experiment(stage / "study", public, source, upstream)

    original, shifted = compare("original", 0), compare("shift", 70)
    assert original["families"] == shifted["families"]
    assert original["policies"] == shifted["policies"]
    assert original["rows"].keys() == shifted["rows"].keys()
    assert any(
        row.get("confirmation") != shifted["rows"][key].get("confirmation")
        for key, row in original["rows"].items()
    )
    # Perturb a selection event in a fresh sealed public fixture. Upstream parent
    # selection can in principle change with S. On this instance it picks the
    # same family, so we can test its entire fitting-only shortlist for equality.
    packet = synthetic.packet

    def new_packet(public, **kwargs):
        template = packet(public.parent / "template", **kwargs)
        public.mkdir()
        for name in ("specification.json", "proposer_prompt.txt"):
            shutil.copyfile(template / name, public / name)
        data = read_seal(template / "train.json")
        row = next(
            item for item in data["rows"] if item["trajectory_id"] == "train_001"
        )
        row["targets"]["v"][-1] += 0.01
        seal(public / "train.json", data)
        return public

    monkeypatch.setattr(synthetic, "packet", new_packet)
    selection_shift = compare("selection-shift", 0)
    assert selection_shift["families"] == original["families"]
    assert any(
        row["selection"] != selection_shift["rows"][key]["selection"]
        for key, row in original["rows"].items()
    )


def test_fitting_exclusions_preserve_all_four_decision_outcomes():
    """Check every combination on a two-fitting-shape, one-selection-shape panel."""
    booleans = (False, True)
    masks = tuple(product(booleans, repeat=2))

    def panel(event, flags, loss):
        features = {str(k): flag for k, flag in enumerate(flags)}
        score = {"features": features, "nmse": loss}
        if loss is None:
            score = {"error": "forecast_failure"}
        return {"events": {event: score}}

    reasons, exclusions = set(), set()
    for parent_f, parent_s in product(masks, booleans):
        parent = {
            "start": "parent",
            "kind": "retain",
            "cost": 1,
            "fitting": panel("train_f", parent_f, 0.09),
            "selection": panel("train_s", [parent_s], 0.09),
        }
        fields = ("selected", "reason", "strict", "eligible_improvements")
        for can_promote, turn, f, s, f_loss, s_loss in product(
            booleans, booleans, masks, booleans, (0.09, 0.1, 0.11, None), (0.09, 0.11)
        ):
            lag = {
                "start": "parent",
                "kind": "lag",
                "cost": 2,
                "turns_reproduced": turn,
                "fitting": panel("train_f", f, f_loss),
                "selection": panel("train_s", [s], s_loss),
            }
            eligible = ["parent"] if can_promote else []
            reason = run._fitting_exclusion(lag, parent["fitting"], can_promote)
            exclusions.add(reason)
            pool = {"parent": parent, "lag": lag}
            select = run.prior.selection_policy.select_forecasts
            full = select(pool, eligible)
            reasons.add(full["reason"])
            if reason != "evaluate_selection":
                safe = select({"parent": parent}, eligible)
                assert all(full[k] == safe[k] for k in fields)
    assert reasons == {
        "strict_adequacy",
        "protected_improvement",
        "retained_parent",
        "no_qualified_parent",
    }
    assert exclusions == {
        "evaluate_selection",
        "original_comparison_only",
        "misses_fitting_turn",
        "failed_fitting_forecast",
        "exceeds_fitting_nmse",
        "loses_protected_fitting_shape",
    }
