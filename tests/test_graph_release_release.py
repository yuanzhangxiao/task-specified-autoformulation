"""Frozen entry point and public boundary, including signed replay."""

import json

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import release
from scripts.graph_release.__main__ import main
from tests.test_graph_release_construct import PROMPT, records
from tests.test_orion_signed import _signed


def test_cli_train_resume_and_replay(tmp_path):
    root = tmp_path / "run"
    p = tmp_path / "public"
    p.mkdir()
    events = records()
    (p / "proposer_prompt.txt").write_text(PROMPT)
    (p / "train.json").write_text(json.dumps({"name": "train", "rows": events[:-1]}))
    path = tmp_path / "events.json"
    path.write_text(json.dumps([inputs(events[-1])]))
    main(["fit", "--public", str(p), "--root", str(root)])
    item = sealed_read(root / "export.json")
    assert item["choice"]["engine"] == "portable"
    assert release.fit_packet(root, p) == item
    target = root / "prediction.json"
    main(
        [
            "predict",
            "--export",
            str(root / "export.json"),
            "--events",
            str(path),
            "--out",
            str(target),
        ]
    )
    assert sealed_read(target)["predictions"][0]["y"] == pytest.approx(
        events[-1]["targets"]["y"]
    )
    with pytest.raises(ValueError, match="unmodified"):
        release.predict(item | {"engine": "bad"}, [inputs(events[-1])])


def test_incorrect_split_ambiguous_keys_and_unsupported(tmp_path):
    (tmp_path / "proposer_prompt.txt").write_text(PROMPT)
    data = tmp_path / "train.json"
    data.write_text('{"name":"train","name":"train","rows":[]}')
    with pytest.raises(ValueError, match="Duplicate"):
        release.packet(tmp_path)
    data.write_text('{"name":"val","rows":[]}')
    with pytest.raises(ValueError, match="train packet"):
        release.packet(tmp_path)
    data.write_text('{"name":"train","rows":[NaN]}')
    with pytest.raises(ValueError, match="Nonfinite"):
        release.packet(tmp_path)
    decline = release.fit(
        tmp_path / "root", "An uninterpretable scientific task.", records()
    )
    assert decline["route"] == "abstain"
    assert decline["engine"] == "protected"
    with pytest.raises(ValueError, match="verified"):
        release.predict(decline, [inputs(records()[0])])


def test_fit_dispatches_on_public_domain_only(tmp_path, monkeypatch):
    _, _, events, generate = _signed(monkeypatch)
    monkeypatch.setattr(release.pool, "generate", generate)
    choice = release.fit(tmp_path, "public", events)
    assert choice["engine"] == "signed"
    assert choice["route"] == "original"
    y = release.predict(choice, [inputs(events[0])])[0]["y"]
    assert y == pytest.approx(events[0]["targets"]["y"])
    assert min(y) < 0
    with pytest.raises(ValueError):
        release.predict(choice, [events[0]])
    with pytest.raises(ValueError, match="one equation"):
        release.predict(choice, [inputs(events[0])], alternative=1)
