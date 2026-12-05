"""End-to-end fitting-only experiment for routing a product through memory."""

import shutil

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_witness_memory_paths as run
from tests.test_run_witness_nonlinear import _history


def test_active_and_inactive_groups_with_matched_budgets_and_strict_replay(
    tmp_path, monkeypatch
):
    public, quiet, upstream = _history(tmp_path, reversal=True)
    source, root = tmp_path / "direct", tmp_path / "paths"
    parent = run.previous.experiment(source, public, quiet, upstream)
    assert parent["status"] == "complete"

    read = run.prior.fixed.pilot.load_rows
    condition = run.solver.prepare
    panels = {tuple(f"train_{i:03}" for i in range(p, 16, 2)) for p in (0, 1)}
    seen = set()

    def training(path, split):
        assert split == "train"
        return read(path, split)

    def record_condition(parent, rows, *args, **kw):
        events = tuple(r["id"] for r in rows)
        assert events in panels
        seen.add(events)
        return condition(parent, rows, *args, **kw)

    monkeypatch.setattr(run.prior.fixed.pilot, "load_rows", training)
    monkeypatch.setattr(run.solver, "prepare", record_condition)
    summary = run.experiment(root, public, source)
    assert summary["status"] == "complete" and seen
    active, inactive = summary["groups"]["even"], summary["groups"]["odd"]
    assert len(active["direction_bounds"]) == 2 and active["capacity"]
    for key in ("direct_1", "both_1", "guided_1"):
        f = active["families"][key]
        assert f["indices"][0] == active["anchor"]["index"]
        assert sorted(f["indices"]) == list(range(len(active["rates"])))
        assert sum(f["statuses"].values()) == f["grid_cells"]
    assert active["families"]["both_1"]["solver_calls"] > 0
    assert (
        active["families"]["guided_1"]["verified"]
        == active["families"]["guided_1"]["reversed"]
    )
    assert not inactive["direction_bounds"] and not inactive["capacity"]
    assert set(inactive["families"]) == {"memory"}
    sealed = sealed_read(root / "choice.json")["folds"]
    for name, fold in summary["folds"].items():
        f, s, c = (
            set(fold["events"][k]) for k in ("fitting", "selection", "confirmation")
        )
        assert (len(f), len(s), len(c), len(f | s | c)) == (8, 4, 4, 16)
        policies = fold["policies"]
        assert (
            len({policies[k]["cells"] for k in ("memory", "direct", "both", "guided")})
            == 1
        )
        if fold["group"] == "odd":
            assert all(
                policies[k] == policies["memory"] for k in ("direct", "both", "guided")
            )
        for key, row in fold["rows"].items():
            assert set(row["fitting"]["events"]) == f
            assert set(row["selection"]["events"]) == s
            assert set(row["confirmation"]["events"]) == c
            assert "confirmation" not in sealed[name]["rows"][key]

    def no_refit(*args, **kwargs):
        pytest.fail("Replay tried to refit an equation")

    monkeypatch.setattr(run.solver, "fit_cell", no_refit)
    assert run.experiment(root, public, source, replay=True) == summary

    # An unrelated but validly resealed upstream fit must fail identity checking.
    record = source / "even" / "memory_0.json"
    old = sealed_read(record)
    old.pop("artifact_sha256")
    forged = tmp_path / "wrong.json"
    sealed_write(forged, old | {"upstream": "0" * 64})
    backup = tmp_path / "original.json"
    shutil.copyfile(record, backup)
    shutil.copyfile(forged, record)
    with pytest.raises(ValueError, match=r"lineage|frozen|differs"):
        run.experiment(root, public, source, replay=True)
    shutil.copyfile(backup, record)

    (root / "even" / "both_1.json").unlink()
    with pytest.raises(ValueError, match="Missing fit receipt"):
        run.experiment(root, public, source, replay=True)
