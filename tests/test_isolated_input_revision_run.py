"""Matched training-only rate trials, promotion, and interrupted-fit bookkeeping."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import run_isolated_input_revision as run


def test_edited_and_control_fits_use_same_rates_and_resume(tmp_path, monkeypatch):
    calls = []

    def fit(problem, a, d, term, *addition, **kwargs):
        calls.append((a, d, addition, kwargs))
        return {"status": "verified", "loss": a**2, "eligible": True}

    monkeypatch.setattr(run.protected, "fit_cell", fit)
    monkeypatch.setattr(run.edit, "fit_cell", fit)

    def score(result, cost):
        return (
            {
                "fit_nmse": result["loss"],
                "eligible": result["eligible"],
                "status": result["status"],
            },
            {"cost": cost},
        )

    def visit(a):
        return {
            "id": f"rate-{a}",
            "rates": [a, 1],
            "status": "verified",
            "fit_nmse": a**2,
            "eligible": True,
        }

    trace = [visit(-1), visit(-2), visit(-1)]
    roster = {"artifact_sha256": "plan-1"}
    controls = {"contrast_bounds": ["bound"], "ranges": ["range"], "endpoints": []}
    args = tmp_path, roster, trace, None, "old", "new", controls, score
    saved, rows = run._arms(*args, False)
    assert [x[:2] for x in calls] == [(-1, 1), (-2, 1)] * 2
    assert all(all(x[-1][k] == v for k, v in controls.items()) for x in calls)
    assert [x[2] for x in calls] == [(), (), ("new",), ("new",)]
    assert all(v["distinct_rates"] == 2 and v["requests"] == 3 for v in saved.values())
    assert all(v["cost"] == 6 for v in rows["revision"].values())

    def forbidden(*a, **kw):
        pytest.fail("strict replay attempted to fit")

    monkeypatch.setattr(run.edit, "fit_cell", forbidden)
    monkeypatch.setattr(run.protected, "fit_cell", forbidden)
    assert run._arms(*args, True) == (saved, rows)
    (tmp_path / "fits/revision/rate--2.json").unlink()
    with pytest.raises(ValueError, match="Missing local rate receipt"):
        run._arms(*args, True)


def test_previous_schedule_rejects_foreign_or_modified_fit_receipt(
    tmp_path, monkeypatch
):
    pair = [-1.0, 2.0]
    relative = run.paths.digest(pair)
    sealed_write(
        tmp_path / "fits" / f"{relative}.json",
        {"upstream": "wrong plan", "result": {"status": "infeasible"}},
    )

    def sample(pairs, design, evaluate):
        evaluate(tuple(pair))

    monkeypatch.setattr(run.previous, "optimize", sample)
    with pytest.raises(ValueError, match="Wrong prior rate fit"):
        run._old_schedule(
            tmp_path, {"artifact_sha256": "plan"}, {}, [pair], [], [], [], None
        )


def test_failed_selection_features_keep_scalar_and_explain_rejection(monkeypatch):
    def measurement(key, loss, passed):
        return {
            "mean_nmse": loss,
            "events": {key: {"features": {"excursion": passed}, "nmse": loss}},
        }

    def panel(model, rows, target, scale):
        return measurement(
            rows[0], 0.003 if model == "edited" else 0.008, model != "edited"
        ), {}

    monkeypatch.setattr(run, "panel", panel)
    parent = {
        "start": "incumbent",
        "kind": "retain",
        "model": "old",
        "cost": 0,
        "fitting": measurement("train_0", 0.02, True),
        "turns_reproduced": True,
    }
    edited = parent | {"model": "edited", "kind": "lag", "cost": 6}
    select = run.choose(parent, {"change": edited}, ["train_1"], "T", 1.0)
    assert select["selected"] == "parent" and not select["eligible_revisions"]
    assert select["diagnostics"]["change"]["lost"] == [["train_1", "excursion"]]
