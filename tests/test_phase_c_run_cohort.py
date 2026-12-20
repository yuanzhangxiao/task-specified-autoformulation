"""The suite wrapper cannot partition, rename channels or peek at later splits."""

import json

import pytest

from scripts.phase_c_run import cohort
from tests.test_automatic_graphs_balance import data


def packet(path):
    text, rows = data()
    path.mkdir()
    (path / "proposer_prompt.txt").write_text(text)
    (path / "train.json").write_text(json.dumps({"name": "train", "rows": rows[::-1]}))
    (path / "val.json").write_text("unreadable")
    (path / "specification.json").write_text("unreadable")
    return path


def test_opaque_paths_dedup_and_exact_resume(tmp_path):
    root = tmp_path / "fit"
    paths = [packet(tmp_path / n) for n in ("a", "b")]
    saved = cohort.fit(root, paths)
    assert len(saved["fits"]) == 1
    result, config = cohort.verify(root, paths)
    assert result == saved == cohort.fit(root, paths[::-1])
    assert len(config["a"]["events"]) == 6
    assert config["a"] == config["b"]
    folder = cohort.fitting(root, config["a"])
    assert folder.name == config["a"]["public"]
    (paths[0] / "proposer_prompt.txt").write_text("changed prose")
    with pytest.raises(ValueError):
        cohort.verify(root, paths)
    with pytest.raises(ValueError):
        cohort.fit(root, paths)


def test_public_boundary(tmp_path):
    folder = packet(tmp_path / "case")
    with pytest.raises(ValueError):
        cohort.manifest(folder, [folder])
    with pytest.raises(ValueError):
        cohort.fit(tmp_path / "out", [folder], 0)
    text, rows = data()
    with pytest.raises(ValueError):
        cohort._one(tmp_path, text, rows, "changed")
    (folder / "train.json").write_text(json.dumps({"name": "unknown", "rows": rows}))
    with pytest.raises(ValueError):
        cohort.manifest(tmp_path / "out", [folder])
