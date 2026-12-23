"""The comparison commit uses no B outcomes or private metadata."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.ordered_assessment import storage, transfer

KEY = "a" * 24


def packet():
    t = np.linspace(0, 1, 7)
    x = np.zeros((4, 2, 7))
    x[::2, 0, 1:3] = 1
    p = {"x": x.tolist(), "y": np.zeros((4, 7)).tolist()}
    return {"time": t.tolist(), "a": p, "b": deepcopy(p), "sd": 0.1, "query": 0}


def release(folder, row):
    digest = storage.export(folder / "public" / (KEY + ".json"), row)
    manifest = storage.export(folder / "manifest.json", {KEY: digest})
    protocol = storage.export(
        folder / "protocol.json",
        {"count": 1, "manifest": manifest, "version": "orion-assessment-1"},
    )
    return {
        "folder": folder,
        "protocol": protocol,
        "manifest": manifest,
        "root": folder / "run",
        "workers": 1,
    }


def test_exact_predictions_have_no_assessment_outcome_input():
    cfg = storage.settings()
    p = packet()
    locked = transfer.issue(*transfer.prep(p, cfg))
    p["b"]["y"] = None
    assert transfer.issue(*transfer.prep(p, cfg)) == locked
    p["truth"] = 1
    with pytest.raises(ValueError):
        transfer.prep(p, cfg)


def test_issue_then_score_and_resume(tmp_path):
    kw = release(tmp_path, packet())
    frozen = transfer.run("issue", **kw)["issued"]
    with pytest.raises(ValueError, match="issued"):
        transfer.run("assess", **kw)
    with pytest.raises(ValueError, match="commitment"):
        transfer.run("assess", **kw, issued="b" * 64)
    before = transfer.run("assess", **kw, issued=frozen)
    answers = storage.read(kw["root"] / "submission.json", before["submission"])
    assert set(answers[KEY]) == {"prob", "keep", "reason"}
    assert sum(answers[KEY]["prob"]) == pytest.approx(1.0)
    assert before == transfer.run("assess", **kw, issued=frozen)
    (tmp_path / "public" / (KEY + ".json")).write_text("{}")
    with pytest.raises(ValueError, match="packet"):
        transfer.run("assess", **kw, issued=frozen)


@pytest.mark.parametrize("data", [True, "1", np.inf])
def test_reject_malformed_input(data):
    p = packet()
    p["b"]["x"][0][1][1] = data
    with pytest.raises(ValueError):
        transfer.prep(p, storage.settings())


def test_initial_state_comparison(tmp_path):
    row = packet()
    for y in row["b"]["y"]:
        y[0] = 1
    kw = release(tmp_path, row)
    frozen = transfer.run("issue", **kw)["issued"]
    with pytest.raises(ValueError, match="preparation"):
        transfer.run("assess", **kw, issued=frozen)
