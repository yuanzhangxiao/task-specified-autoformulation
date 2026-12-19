"""Ensure the omission audit locks decisions and every missing event."""

import json

import pytest

from scripts.graph_release import development
from tests.test_graph_release_construct import PROMPT, records
from tests.test_graph_release_flow_search import simulated


def packet(path, r, text=PROMPT):
    path.mkdir()
    (path / "proposer_prompt.txt").write_text(text)
    (path / "train.json").write_text(json.dumps({"name": "train", "rows": r}))
    return path


def test_auto_expansion_keeps_first_pass_and_scores_all_events(tmp_path):
    p = packet(
        tmp_path / "trial",
        simulated(),
        PROMPT + " u must affect y. v must affect y. Error bound for y = .0001.",
    )
    root = tmp_path / "out"
    result = development.run(root, [p])
    stats = result["cases"]["trial"]["stats"]
    assert stats["first"]["forecasted"] == 0
    assert stats["final"]["forecasted"] == 4
    assert stats["final"]["passed"]
    assert development.run(root, [p]) == result
    with pytest.raises(ValueError, match="changed"):
        development._models(root / "trial" / "fold-1", {})


def test_bad_splits_and_fresh_inputs(tmp_path):
    p = packet(tmp_path / "trial", records())
    with pytest.raises(ValueError, match="unique"):
        development.manifest([p, p])
    with pytest.raises(ValueError, match="packets"):
        development.manifest([])
    with pytest.raises(ValueError, match="Changed training"):
        development.fit((tmp_path, p, "fold-0", {"omit": [], "public": "x"}))
