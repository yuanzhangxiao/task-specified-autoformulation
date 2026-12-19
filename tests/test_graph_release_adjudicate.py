"""Independent checks of the evidence and the operational decision boundary."""

import json

import numpy as np
import pytest

from scripts.graph_release import adjudicate as a
from scripts.graph_release import pipeline
from scripts.graph_release import projection_study as ps


def cohort():
    x, b = ps.generate(ps.CASES["strong"], 0)
    c = ps.language.interpret(ps.PROMPT, x)
    issued = {
        "members": {
            "constant": {
                "cost": 0,
                "prediction": [{"y": [0.0] * 17} for _ in b],
                "support": [],
            },
            "two": {
                "cost": 2,
                "prediction": [r["targets"] for r in b],
                "support": [["u", "y", "path"], ["v", "y", "path"]],
            },
        }
    }
    return c, x, b, issued


@pytest.mark.parametrize("rule", ["gaussian", "paired"])
def test_certification_positive_and_budget_interruption(rule):
    c, x, b, issued = cohort()
    out = a.evaluate(c, x + b, b, issued, rule)
    assert out["status"] == "assessed"
    assert out["review"]["action"] == "review_prohibition"
    assert out["local"]["used"] > 0
    assert (out["bayesian"] is None) == (rule == "paired")
    if out["bayesian"]:
        assert out["bayesian"]["statements"]["y/forbidden_u"]["posterior_named"] < 0.001
    screen, report, _ = a.simultaneous(c, b, issued, rule, work=0, budget=100)
    assert report["unverified"] and screen.consistent((1 << len(screen.atoms)) - 1)
    with pytest.raises(ValueError):
        a.evaluate(c, x + b, x, issued, rule)


def test_extreme_offset_withholds_instead_of_falsely_challenging_ban(tmp_path):
    rows = []
    for i in range(12):
        rows.append(
            {
                "trajectory_id": f"train_{i:03}",
                "time": [0.0, 1.0, 2.0],
                "inputs": {"u": [0.0, float(i), float(2 * i)]},
                "covariates": {},
                "auxiliaries": {},
                "targets": {"y": [10000.000000000004] * 3},
            }
        )
    text = (
        "Predict y. Use measured initial values. "
        "u cannot affect y. Gaussian SD for y = 1e-12."
    )
    root = tmp_path / "fit"
    pipeline.fit(root, text, rows)
    (tmp_path / "proposer_prompt.txt").write_text(text)
    (tmp_path / "train.json").write_text(json.dumps({"rows": rows, "name": "train"}))
    result = a.run(tmp_path / "summary", root, tmp_path)
    assert (
        result["status"] == "unresolved" and result["reason"] == "measurement_precision"
    )
    assert result["review"] is None
    assert result == a.run(tmp_path / "summary", root, tmp_path)
    with pytest.raises(ValueError, match="frozen"):
        a.run(tmp_path / "summary", root, tmp_path, rule="paired")


def test_both_aliases_are_collectively_supported():
    c, x, b, issued = cohort()
    for r in x + b:
        r["inputs"]["v"] = list(r["inputs"]["u"])
    c = ps.language.interpret(ps.PROMPT.replace("v must", "v cannot"), x)
    for r in b:
        r["targets"]["y"] = (10 * np.array(r["inputs"]["u"])).tolist()
    out = a.evaluate(c, x + b, b, issued, "gaussian")
    assert out["review"]["action"] == "review_prohibition"
    assert {f[0] for f in out["review"]["necessary_but_forbidden"]} == {"u", "v"}
    p = out["bayesian"]["statements"]["y/forbidden_u"]
    assert p["alias_and_outside"]["upper"] > 0.999
    assert p["alias_and_outside"]["lower"] < 0.001
