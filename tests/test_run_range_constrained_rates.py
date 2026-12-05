"""Matched fixed-rate fitting, training-only promotion, and interrupted run recovery."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import audit_range_selection
from scripts import run_range_constrained_rates as run
from tests.test_run_witness_nonlinear import _history


def test_matched_rates_replay_previous_menu_and_keep_ranges_on_training(
    tmp_path, monkeypatch
):
    public, quiet, baseline = _history(tmp_path, reversal=True)
    hist, source, fractions, endpoints, reference, out = [
        tmp_path / name
        for name in ("hist", "paths", "fractions", "ends", "local", "range")
    ]
    run.paths.previous.experiment(hist, public, quiet, baseline)
    run.paths.experiment(source, public, hist)
    run.prior.experiment(fractions, public, hist, source)
    run.local.old.experiment(endpoints, public, hist, source, fractions)
    run.local.ceiling.experiment(
        endpoints / "even/linear-ceiling", public, hist, source
    )

    def nominate(rows):
        row = next(r for r in rows if r["result"]["status"] != "certified_infeasible")
        a, d = row["rates"]
        return {
            "term": row["term"],
            "term_index": row["term_index"],
            "pairs": [[a, d], [a, d * 1.02]],
            "old_pair_indices": {"0": row["rate_index"]},
        }

    monkeypatch.setattr(run.local.refine, "nominate_grid", nominate)
    previous = run.local.experiment(reference, public, hist, source, endpoints)
    read = run.paths.prior.fixed.pilot.load_rows
    control_fit = run.solver.fit_cell
    attempted = []

    def load_train(path, name):
        assert name == "train"
        return read(path, name)

    def fit(problem, *args, **kwargs):
        assert set(problem.events) == set(previous["groups"]["even"]["events"])
        assert all(i["event"] in problem.events for i in kwargs["ranges"])
        attempted.append(args[:2])
        return control_fit(problem, *args, **kwargs)

    monkeypatch.setattr(run.paths.prior.fixed.pilot, "load_rows", load_train)
    monkeypatch.setattr(run.solver, "fit_cell", fit)
    args = (out, public, hist, source, endpoints, reference)
    result = run.experiment(*args)
    assert result["cells"] == previous["cells"] > 0
    even = result["groups"]["even"]
    assert len(attempted) == even["fit_count"] == even["cells"] - even["skipped"] > 0
    assert even["reused_count"] + even["solve_count"] == even["fit_count"]
    assert even["old_fit_count"] == previous["groups"]["even"]["fit_count"]
    assert even["grid"] == previous["groups"]["even"]["grid"]
    assert result["groups"]["odd"]["cells"] == 0
    choice = sealed_read(out / "choice.json")
    for k, fold in result["folds"].items():
        assert fold["baseline"] == previous["folds"][k]["expanded"]
        assert "confirmation_nmse" not in choice["folds"][k]["expanded"]
        assert set(fold["baseline"]["eligible_revisions"]) <= set(
            fold["expanded"]["eligible_revisions"]
        )
        assert len(set.union(*(set(x) for x in fold["events"].values()))) == 16

    diagnostic = audit_range_selection.audit(public, out)
    assert diagnostic["choice"] == choice["artifact_sha256"]
    for key, fold in diagnostic["folds"].items():
        assert fold["n"] == result["groups"][key.split("_")[0]]["added_options"]
        if fold["n"]:
            qualified = result["folds"][key]["expanded"]["eligible_revisions"]
            assert fold["counts"]["promoted"] == sum(
                k.startswith("range/") for k in qualified
            )
            assert set(fold["panels"]) == {"fitting", "selection"}
    assert audit_range_selection.audit(public, out) == diagnostic

    def forbid(*args, **kwargs):
        pytest.fail("Replay ran a fit or recomputed a certificate")

    monkeypatch.setattr(run.solver, "fit_cell", forbid)
    monkeypatch.setattr(run.solver, "fraction_certificate", forbid)
    assert run.experiment(*args, replay=True) == result
    next((out / "even/fits").rglob("*.json")).unlink()
    with pytest.raises(ValueError, match="Missing local rate receipt"):
        run.experiment(*args, replay=True)
