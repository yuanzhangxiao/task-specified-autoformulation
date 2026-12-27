"""Receipt, resume, and public split boundaries for the probe study."""

from dataclasses import asdict

import pytest

from autoformalism.benchmarks.audited_release import seal
from autoformalism.fitting.public_fitting import content_sha256
from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier import fit_panel, probes, training
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator


def packet(tmp, split="train"):
    b = brief()
    raw, model = oscillator()
    rows = []
    for row in raw:
        row["external_inputs"] = row.pop("inputs")
        row["fixed_covariates"] = row.pop("covariates")
        rows.append(row)
    task = b.task.model_dump(mode="json", exclude_none=True)
    law = {"post_start_errors": "none"}
    record = {"name": split, "rows": rows, "fingerprint": content_sha256(rows)}
    key = content_sha256([b.text, task, law, record])[:16]
    folder = tmp / ("packet_" + key)
    for name, payload in [("task", task), ("observation", law), ("train", record)]:
        seal(folder / f"{name}.json", payload)
    (folder / "proposer_prompt.txt").write_text(b.text)
    return folder, model


def test_no_other_split_or_extra_files(tmp_path):
    p, _ = packet(tmp_path, "val")
    with pytest.raises(ValueError, match="training packet"):
        training.receive(p)
    p, _ = packet(tmp_path)
    (p / "hint").touch()
    with pytest.raises(ValueError, match="public packet"):
        training.receive(p)


def test_resume_and_refuse_different_plan(tmp_path, monkeypatch):
    p, m = packet(tmp_path)
    slots = {"x": {"model": asdict(m), "structure": m.key, "start": 0}}
    monkeypatch.setattr(probes, "roster", lambda t: slots)
    dst = tmp_path / "run"
    args = (p, dst, {q.name: ids.sha(q) for q in p.iterdir()}, "abc")
    key, digest = fit_panel.run(args)
    assert key == p.name
    data = fit_panel.restore(p, dst, digest, "abc")
    assert data["x"]["result"]["loss"] < 1e-6
    monkeypatch.setattr(probes, "trial", lambda *_: pytest.fail("repeated work"))
    assert fit_panel.run(args) == (key, digest)
    with pytest.raises(ValueError):
        fit_panel.run((*args[:-1], "changed"))
    (dst / "x.json").write_text("{}")
    with pytest.raises(ValueError):
        fit_panel.restore(p, dst, digest, "abc")
