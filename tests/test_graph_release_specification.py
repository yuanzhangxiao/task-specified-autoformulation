"""Counterfactual proposals preserve the scientist's deployment instructions."""

import json

import numpy as np
import pytest

from scripts.graph_release import closure, language, pipeline
from scripts.graph_release import specification as s
from scripts.graph_release.topology import Fact
from tests.test_graph_release_construct import PROMPT, records


def test_collective_ban_is_disputed_without_choosing_one_of_two_aliases():
    c = language.interpret(
        PROMPT + " u cannot affect y. v cannot influence y.", records()
    )
    cuts = closure.Constraints((Fact("u", "y"), Fact("v", "y")), (1, 2), 4, 1, 0)
    report = s.reflect(c, cuts, keep=2)
    assert len(report["necessary_but_forbidden"]) == 2
    assert not report["original"]["examples"]
    assert report["action"] == "review_prohibition"
    assert {x["requires_permission"][0] for x in report["review_only"]["examples"]} == {
        ("u", "y"),
        ("v", "y"),
    }
    c = language.interpret(
        PROMPT + " u cannot affect y. v must influence y.", records()
    )
    report = s.reflect(c, cuts)
    assert report["review_only"] is None
    assert not report["required"][0]["jointly_supported"]
    assert report["original"]["examples"][0]["dependencies"] == ["v to y direct"]
    assert s.reflect(c, closure.Constraints((), (), 1, 1, 0))["original"] is None


def test_starts_and_explicit_delay_remain_distinct():
    c = language.interpret(
        PROMPT + " u must affect y through a hidden state.", records()
    )
    report = s.reflect(
        c, closure.Constraints((Fact("u", "y", "memory"),), (0,), 1, 1, 0)
    )
    assert not report["required"][0]["jointly_supported"]
    assert report["original"]["examples"][0]["cost"] == 3


def test_end_to_end_challenge_and_no_refit(tmp_path):
    rows = records(n=8)
    for r in rows:
        r["inputs"]["v"] = [0.0] * 17
        x = [2.0]
        for u in r["inputs"]["u"][:-1]:
            x.append(float(2.0 + u + (x[-1] - 2.0 - u) * np.exp(-4.0 / 16)))
        r["targets"]["y"] = x
    text = PROMPT + " u cannot affect y. Gaussian SD for y = .01."
    (tmp_path / "proposer_prompt.txt").write_text(text)
    (tmp_path / "train.json").write_text(json.dumps({"name": "train", "rows": rows}))
    fit = tmp_path / "fit"
    original = pipeline.fit(fit, text, rows)
    assert original["route"] == "abstain"
    out = tmp_path / "evidence"
    report = s.run(out, fit, tmp_path)
    assert report["review"]["action"] == "review_prohibition"
    assert report["review"]["review_only"]["examples"][0]["requires_permission"] == [
        ["u", "y"]
    ]
    assert s.run(out, fit, tmp_path) == report
    assert original == s.sealed_read(fit / "export.json")
    with pytest.raises(ValueError, match="Changed release"):
        s._inputs(fit, text + " ", rows)
    with pytest.raises(ValueError, match="frozen"):
        s.run(out, fit, tmp_path, alpha=0.05)
