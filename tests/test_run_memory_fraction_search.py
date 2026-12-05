"""The fractional repair search uses disjoint training panels and replays its fits."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_memory_fraction_search as run
from tests.test_run_witness_nonlinear import _history


def test_refinement_keeps_all_passing_to_failing_intervals():
    assert run.refinement_fractions((0, 0.25, 0.5, 0.75, 1), {0, 0.5}, 2) == [
        0.125,
        0.625,
    ]
    assert not run.refinement_fractions((0, 0.5, 1), set())


def test_second_certificate_can_skip_when_knot_screen_is_unresolved(tmp_path):
    profile = run.screen.Screen(reason="singular extremum response")
    table = [
        (
            0,
            8,
            {},
            [0.0, 1.0],
            [profile],
            [{"status": "certified_upper", "upper_fraction": 0.125}],
        )
    ]
    live, excluded, proofs = run._fit_wave(
        table, [0.0, 0.125, 0.25], tmp_path, "id", None, [], "y", False
    )
    assert [f for _, f, _ in live[0][-2]] == [0.0, 0.125]
    assert [f for _, f, _ in excluded[0][-2]] == [0.25]
    assert proofs["00/008/1-4"]["ceiling_skip"]
    assert not proofs["00/008/1-4"]["summed_knot_skip"]


def test_training_only_search_full_reference_and_resume(tmp_path, monkeypatch):
    public, quiet, baseline = _history(tmp_path, reversal=True)
    history, source, root = [tmp_path / k for k in ("direct", "paths", "fractions")]
    run.paths.previous.experiment(history, public, quiet, baseline)
    run.paths.experiment(source, public, history)
    original = run.paths.prior.fixed.pilot.load_rows

    def training_only(public, split):
        assert split == "train"
        return original(public, split)

    monkeypatch.setattr(run.paths.prior.fixed.pilot, "load_rows", training_only)
    result = run.experiment(root, public, history, source)
    assert result["status"] == "complete" and result["cells"] > 0
    assert not (root / "audit.json").exists()
    assert result == run.experiment(root, public, history, source, audit=True)
    assert sealed_read(root / "audit.json")["choices_equal"]
    assert result["groups"]["odd"]["fractions"] == []
    choices = sealed_read(root / "choice.json")["folds"]
    for name, fold in choices.items():
        assert "confirmation_nmse" not in fold
        assert len(set.union(*(set(s) for s in fold["events"].values()))) == 16
        assert result["folds"][name]["selected"] == fold["selected"]

    def no_fit(*args, **kwargs):
        pytest.fail("Replay attempted to fit")

    monkeypatch.setattr(run.paths.solver, "fit_cell", no_fit)
    assert (
        run.experiment(root, public, history, source, replay=True, audit=True) == result
    )
    next((root / "even" / "fits").rglob("*.json")).unlink()
    with pytest.raises(ValueError, match="Missing fit receipt"):
        run.experiment(root, public, history, source, replay=True, audit=True)


def test_unavailable_forward_response_keeps_candidate_live(monkeypatch):
    from types import SimpleNamespace

    def overflow(*args):
        raise FloatingPointError("unit response overflow")

    monkeypatch.setattr(run.paths.solver, "response_columns", overflow)
    contrast = SimpleNamespace(time=[0, 1], weights={"a": 1, "b": -1})
    profile, cap = run._rate_evidence(contrast, [-1, 1], [], [1, 1], 2, 1.0)
    assert not profile.evaluate(0.5)["prune"]
    assert cap["status"] == "unresolved"
