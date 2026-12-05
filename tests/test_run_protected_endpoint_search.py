"""Matched grids, protected forecast replay and cold-fit accounting."""

from pathlib import Path

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_protected_endpoint_search as run
from tests.test_run_witness_nonlinear import _history


def test_replay_comparison_uses_identical_cells_and_data(tmp_path, monkeypatch):
    public, quiet, baseline = _history(tmp_path, reversal=True)
    history, source, reference, root = (
        tmp_path / s for s in ("direct", "paths", "fractions", "endpoints")
    )
    run.paths.previous.experiment(history, public, quiet, baseline)
    run.paths.experiment(source, public, history)
    old = run.prior.experiment(reference, public, history, source)
    original = run.endpoints.fit_cell
    original_scores = run.paths.prior.fixed.pilot.load_rows
    attempts = []

    def read_train(folder, split):
        assert split == "train"
        return original_scores(folder, split)

    def refit(problem, feedback, decay, term, *, contrast_bounds, endpoints):
        assert {r["event"] for r in endpoints} <= problem.events.keys()
        attempts.append((feedback, decay, tuple(term["inputs"])))
        return original(
            problem,
            feedback,
            decay,
            term,
            contrast_bounds=contrast_bounds,
            endpoints=endpoints,
        )

    monkeypatch.setattr(run.endpoints, "fit_cell", refit)
    monkeypatch.setattr(run.paths.prior.fixed.pilot, "load_rows", read_train)
    args = (root, public, history, source, reference)
    result = run.experiment(*args)
    assert result["status"] == "complete"
    assert len(attempts) == result["cells"] - result["skipped"] > 0
    assert (result["cells"], result["skipped"]) == (old["cells"], old["skipped"])
    for group_name, group in result["groups"].items():
        group_dir = root / group_name
        marks = sealed_read(group_dir / "search.json")
        roster = sealed_read(group_dir / "roster.json")
        base, new = marks["arms"]["control"], marks["arms"]["constrained"]
        assert set(base) == set(new) == set(roster["live"])
        assert set(marks["control_endpoint_feasible_ids"]) <= set(base)
        assert group["control"]["best"] == old["groups"][group_name]["best"]
        for k, row in new.items():
            ref = sealed_read(
                reference / group_name / "fits" / Path(k).with_suffix(".json")
            )["result"]
            cell = sealed_read(group_dir / "fits" / Path(k).with_suffix(".json"))[
                "result"
            ]
            assert (cell["feedback"], cell["decay"]) == (ref["feedback"], ref["decay"])
            assert row["status"] == cell["status"]
            if "model" in cell:
                assert cell["endpoint_audit"]["passed"]
                assert not {
                    (r["event"], r["feature"]) for r in roster["obligations"]
                } & {tuple(r) for r in row["lost_features"]}
                if "model" in ref:
                    assert (
                        cell["model"]["quadratic"]["inputs"]
                        == ref["model"]["quadratic"]["inputs"]
                    )
    choice = sealed_read(root / "choice.json")
    for key, fold in choice["folds"].items():
        events = [set(v) for v in fold["events"].values()]
        assert len(set.union(*events)) == sum(map(len, events)) == 16
        assert fold["control"]["selected_model"] == old["folds"][key]["selected_model"]
        assert "confirmation_nmse" not in fold["constrained"]
        assert (
            result["folds"][key]["control"]["confirmation_nmse"]
            == old["folds"][key]["confirmation_nmse"]
        )
        if key.startswith("odd"):
            assert fold["control"] == fold["constrained"] == fold["retained"]

    # A failed cold solve must leave every eligible archived forecast available
    # in the separately labelled fallback comparison, without crediting it as new.
    def unresolved(problem, feedback, decay, term, **kwargs):
        return {"feedback": feedback, "decay": decay, "status": "unresolved"}

    choose = run.prior._choose
    available = []

    def candidates(parent, rows, selection, target, scale):
        available.append(set(rows))
        return choose(parent, rows, selection, target, scale)

    monkeypatch.setattr(run.endpoints, "fit_cell", unresolved)
    monkeypatch.setattr(run.prior, "_choose", candidates)
    failed = run.experiment(tmp_path / "unresolved", *args[1:])
    active = failed["groups"]["even"]
    archived = {
        k
        for k, v in sealed_read(root / "even" / "search.json")["arms"][
            "control"
        ].items()
        if v.get("reversed") and v.get("eligible")
    }
    assert archived and {f"archive/{k}" for k in archived} in available
    assert active["constrained"]["best"] is None
    assert active["constrained"]["statuses"] == {
        "unresolved": active["cells"] - active["skipped"]
    }
    assert set(active["lost_ids"]) == archived
    monkeypatch.setattr(run.prior, "_choose", choose)

    def no_fit(*args, **kwargs):
        pytest.fail("Strict replay attempted another fit")

    monkeypatch.setattr(run.endpoints, "fit_cell", no_fit)
    assert run.experiment(*args, replay=True) == result
    paths = list((root / "even" / "fits").rglob("*.json"))
    saved = sealed_read(paths[0])
    paths[0].unlink()
    with pytest.raises(ValueError, match="Missing constrained fit receipt"):
        run.experiment(*args, replay=True)
    # A correctly sealed receipt from an unrelated fitter must still fail closed.
    sealed_write(paths[0], {"upstream": "bad", "result": saved["result"]})
    with pytest.raises(ValueError, match="Upstream identity changed"):
        run.experiment(*args, replay=True)


def test_feasible_incumbents_are_kept_from_fitting_events_only():
    def row(terminal, late):
        return (
            {
                "fitting": {
                    "events": {
                        "train_001": {
                            "features": {
                                "terminal_level": terminal,
                                "late_change": late,
                            }
                        }
                    }
                }
            },
            {},
        )

    records = {
        "pass": row(True, True),
        "miss": row(False, True),
        "inapplicable": row(True, None),
    }
    obligations = [
        {"event": "train_001", "feature": f} for f in ("late_change", "terminal_level")
    ]
    assert run._protected_ids(records, obligations) == {"pass"}
