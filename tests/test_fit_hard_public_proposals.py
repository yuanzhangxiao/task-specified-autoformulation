"""Exercise deterministic resume, explicit seed exclusions and blind forecasts."""

import numpy as np
import pytest

pytest.importorskip("casadi")
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import fit_hard_public_proposals as run
from scripts.report_hard_public_proposals import report


def test_training_freeze_resume_and_forecast_all_qualified(tmp_path, monkeypatch):
    source, public, root = (tmp_path / k for k in ["input", "data", "fits"])
    public.mkdir()
    for f in ["proposer_prompt.txt", "train.json", "specification.json"]:
        (public / f).write_text(f)
    model = {
        "states": {"T": {"rhs": "a", "initial": "T0"}},
        "parameters": {},
        "target": "T",
        "algebraic": {},
        "notes": "Known constant forcing.",
    }
    other = dict(model, states={"T": {"rhs": "0", "initial": "T0"}})
    models = {"seed-100": model, "seed-102": other}
    monkeypatch.setattr(
        run,
        "provenance",
        lambda *a: {
            "models": models,
            "excluded": {"seed-101": {"reason": "missing equation"}},
        },
    )
    monkeypatch.setattr(
        run.replies.worker, "load_manifest", lambda *a: {"sha256": "seed"}
    )
    monkeypatch.setattr(
        run.discovery, "metadata", lambda p: ("T", {"a": "1", "T": "K"})
    )
    called = []

    def rows(p, split):
        called.append(split)
        if split == "val":
            assert (root / "frozen.json").is_file()
        t = np.linspace(0.0, 3.0, 31)
        return {
            f"{split}_{i:03}": {
                "time": t.tolist(),
                "supplied": {"a": np.ones_like(t).tolist()},
                "targets": {"T": (300 + i + t).tolist()},
            }
            for i in range(16 if split == "train" else 4)
        }

    monkeypatch.setattr(run.discovery, "load_rows", rows)
    assert run.run(root, source, public, True)["selected"] == "seed-100"
    assert called == ["train"]
    frozen = sealed_read(root / "frozen.json")
    result = run.run(root, source, public)
    assert result["validation"]["seed-100"]["mean_nmse"] < 1e-15
    assert result["validation"]["seed-102"]["mean_nmse"] > 1e-3
    assert sealed_read(root / "frozen.json") == frozen
    assert report(root).is_file()
    assert (root / "validation-trajectories.png").is_file()


def test_source_receipt_binding_detects_mixed_replies(tmp_path, monkeypatch):
    import json

    source = tmp_path / "campaign"
    cache = source / "generate-responses"
    cache.mkdir(parents=True)
    public = tmp_path / "public-hard"
    seed, call = "seed-100", {"seed": 100}
    plan = {"benchmark": public.name, "sha256": "m", "requests": {seed: call}}
    monkeypatch.setattr(run.replies.worker, "load_manifest", lambda src: plan)
    model = {"dummy": "original response"}
    response = {"choices": [{"message": {"content": json.dumps(model)}}]}
    receipt = {
        "manifest_sha256": "m",
        "request_sha256": run.replies.digest(call),
        "status": "responded",
        "response": response,
        "response_sha256": run.replies.digest(response),
    }
    (cache / f"{seed}.json").write_text(json.dumps(receipt))
    path = source / "transcriptions.json"
    spec = {
        "models": {seed: {"reply_sha256": run.replies.digest(model)}},
        "excluded": {},
    }
    path.write_text(json.dumps(spec))
    assert run.provenance(source, public) == spec
    spec["models"][seed]["reply_sha256"] = "other"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="bound"):
        run.provenance(source, public)
