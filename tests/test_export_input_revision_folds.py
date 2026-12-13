"""Input revisions must preserve the construction split and Orion interface."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import export_construction_folds as original
from scripts import export_input_revision_folds as export
from scripts import run_automatic_construction as run
from scripts import run_staged_fitting as fitting


def _example(sources, form="parent"):
    return {
        "graph": {
            "variable_types": {"T": "differential"},
            "sources": {"T": sources},
            "initializers": {"T": {"mode": "observed_initial", "channel": "T"}},
        },
        "formula": {
            "equations": {"T": " + ".join(sources)},
            "initializers": {},
            "parameters": {},
        },
        "evidence": {},
        "revision": {"form": form},
    }


def test_export_fitting_rows_only_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "TASKS", {"cstr-easy": run.TASKS["cstr-easy"]})
    monkeypatch.setattr(run, "construct", lambda *_: [_example(["Cf", "Tf", "Tj"])])
    read = run.events

    def train(packet, split):
        assert split == "train"
        return read(packet, split)

    monkeypatch.setattr(run, "events", train)
    monkeypatch.setattr(fitting, "fit_candidate", lambda *_: pytest.fail("fit"))
    monkeypatch.setattr(run, "fit_formula", lambda *_: pytest.fail("fit"))
    source, dest = tmp_path / "source", tmp_path / "revised"
    baseline = original.build(source)
    seen = []

    def nominate(spec, rows):
        assert spec == _example(["Cf", "Tf", "Tj"])
        ids = [r["trajectory_id"] for r in rows]
        seen.append(ids)
        children = []
        if "train_000" in ids:
            children = [
                _example(["Cf", "Tf", "Tj"], "still_unused"),
                _example(["Cf", "Tf", "Tj", "Tjf"], "direct"),
                _example(["Cf", "Tjf"], "lost_feed_temperature"),
            ]
        return {
            "status": "proposed" if children else "abstain",
            "reason": "",
            "driver": "Tjf",
            "target": "T",
            "pairs": [],
            "candidates": children,
        }

    monkeypatch.setattr(export.revision, "nominate", nominate)
    result = export.build(dest, source)
    assert result["optimizer_fits"] == 0
    assert result["sources"]["parent_manifest"] == baseline["artifact_sha256"]
    plan, panels, tasks = fitting.inputs(dest)
    assert len(seen) == len(panels) == 4
    for ids, (key, panel) in zip(seen, panels.items(), strict=True):
        assert panel["fit_ids"] == ids
        assert set(ids).isdisjoint(plan["omitted"][key])
        assert panel["parent_panel"] == baseline["panels"][key]["sha256"]
        decision = panel["nominations"][f"{key}-01"]
        if "train_000" not in ids:
            assert decision["status"] == "abstain" and not panel["candidates"]
            continue
        assert len(decision["rejected"]) == 2
        first, last = decision["rejected"]
        assert first["support"]["missing_inputs"] == ["Tjf"]
        assert "missing thermal driver role" in last["preflight"]["reasons"]
        (child,) = panel["candidates"]
        assert child["parent_id"] == f"{key}-01"
        assert child["driver"] == "Tjf" and child["target"] == "T"
        assert child["form"] == "direct" and child["preflight"]["reasons"] == []
        assert child["support"]["inputs"]["Tjf"]["reachable_targets"] == ["T"]
        assert decision["accepted"] == [child["id"]]
    monkeypatch.setattr(export.revision, "nominate", lambda *_: pytest.fail("rerun"))
    assert export.build(dest, source) == result
    previous = tasks["cstr-easy"]
    with pytest.raises(ValueError, match="Fitting subset differs"):
        export._revise(key, panel, plan["contracts"]["cstr-easy"], previous)
    with pytest.raises(ValueError, match="separate"):
        export.build(source, source)
    (dest / "cstr-easy-1.json").write_text("{}")
    with pytest.raises(ValueError, match="digest differs"):
        export.build(dest, source)
    assert sealed_read(source / "manifest.json") == baseline


def test_changed_fitting_measurement_blocks_revision():
    rows = [{"trajectory_id": "train_A", "targets": {"T": [12, 13]}}]
    source = {"fit_ids": ["train_A"], "fit_data_sha256": content_hash(rows)}
    rows[0]["targets"]["T"][1] = 18
    with pytest.raises(ValueError, match="Fitting subset differs"):
        export._revise("example", source, {}, rows)
