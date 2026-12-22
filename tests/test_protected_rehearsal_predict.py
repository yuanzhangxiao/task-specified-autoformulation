"""Blind numerical replay and stage receipts, including a genuine new state."""

from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import equations, replay
from scripts.graph_release import locks
from scripts.protected_rehearsal import deliver, predict, wiring
from tests.test_protected_rehearsal_nominate import example


@pytest.mark.parametrize("kind", ["direct", "lag"])
def test_replay_intervention_after_discarding_all_future_values(monkeypatch, kind):
    study, grid, proof, base, focus = example(kind)
    link = {"kind": kind, "driver": "b", "scale": 1.0, "port": 0}
    start = [1.0] if kind == "direct" else [1.0, np.log(0.8)]
    m = wiring.convert(study.team.law, base["model"], kind, start)
    settings = {
        "model": m,
        "parts": grid["fine"],
        "route": link,
        "choice": "new",
        "target": focus["target"],
    }
    study.record["layout"] = {
        "inputs": ["b", "u"],
        "auxiliaries": [],
        "covariates": [],
        "initial": ["height"],
    }
    q = [inputs(r) for r in study.rows]
    chosen = 1
    event = q[chosen]
    field = study.team.law

    def system(r, items):
        indices = [q.index(v) for v in items]
        return replace(
            study.team,
            law=replace(field, schedules=[field.schedules[j] for j in indices]),
        )

    monkeypatch.setattr(predict.system.System, "load", system)
    monkeypatch.setattr(predict.rollout, "_flags", lambda *args: {})
    full, audit = predict.bind(study.record, settings, proof, q)
    explicit = equations.describe(full.law, m)
    assert len(explicit["dynamics"]) == 2 + (kind == "lag")
    alternate = replay.alternative(full.law, m, settings["parts"])
    data = {"primary": settings, "graph": audit, "scales": study.scales}
    args = [data, {"order": ["main"], "design": {}}, {"main": study.record}, proof]
    out = predict.one(*args, event)
    assert not out["fallback"] and out["primary"] == "new"
    np.testing.assert_allclose(
        out["predicted"]["height"], alternate[chosen][:, 0], atol=1e-6
    )
    np.testing.assert_allclose(
        out["predicted"]["height"], study.observations[chosen][:, 0], atol=1e-10
    )
    with pytest.raises(ValueError, match="input-only"):
        predict.one(*args, event | {"targets": study.rows[chosen]["targets"]})
    with pytest.raises(ValueError, match="Restored graph"):
        predict.one(data | {"graph": {}}, *args[1:], event)
    with pytest.raises(ValueError):
        predict.bind(study.record, settings | {"parts": 27}, proof, q)


def test_sealed_outputs_bind_selection_and_each_request(tmp_path: Path):
    events = [{"initial": {"x": 0.0}}]
    ref = {"public": "alpha", "count": len(events)}
    spec = {"public": "alpha", "selection": "choice"}
    models = {"tasks": {"abc": spec}}
    folder = tmp_path / "issued/alpha"
    row = {"design": content_hash(events[0]), "fallback": False}
    key = content_hash(["pin", spec, events[0]])
    locks.stage(folder, "event-0", key, lambda: row)
    saved = sealed_write(
        folder / "predictions.json",
        {"selection": "choice", "predictions": [row], "plan": "pin"},
    )
    info = {"receipt": saved["artifact_sha256"], "count": 1, "fallbacks": 0}
    issued = {"tasks": {"abc": info}, "plan": "pin"}
    args = (tmp_path, "abc", ref, models, issued)
    assert deliver.read(*args, events) == saved
    with pytest.raises(ValueError, match="differs"):
        deliver.read(*args, [{"initial": {"x": 1.0}}])
    info["fallbacks"] += 1
    with pytest.raises(ValueError, match="manifest"):
        deliver.read(*args, events)


def test_minimal_model_archive_is_stable(tmp_path):
    model = {"public": "sample", "order": ["first", "last"]}
    manifest = sealed_write(tmp_path / "manifest.json", {"tasks": {"abc": model}})
    sealed_write(tmp_path / "sample/selection.json", {})
    for f in deliver.portable._names(model):
        sealed_write(tmp_path / "sample/base" / f, {"example": f})
    sealed_write(tmp_path / "sample/base/unrelated.json", {})
    p = deliver.archive(tmp_path, manifest)
    with ZipFile(p) as z:
        assert "sample/base/unrelated.json" not in z.namelist()
        assert "sample/base/models/last.json" in z.namelist()
    assert p.read_bytes() == deliver.archive(tmp_path, manifest).read_bytes()
