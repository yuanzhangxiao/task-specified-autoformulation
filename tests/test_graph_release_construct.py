"""Whole-graph construction from observed training events and sentences."""

import numpy as np

from scripts.graph_release import construct, language, locks
from scripts.graph_release.topology import Fact

PROMPT = "Predict y. Use observed initial values."


def records(*, pattern="linear", n=6, targets=1, same=False):
    rows = []
    for i in range(n):
        t = np.linspace(0, 1, 17)
        u = np.sin(t * (2 + i)) * (-1) ** i
        v = u if same else (np.cos((i + 1) * t) - 1.0) * (1 + i / n)
        forcing = u * v if pattern == "product" else u
        y = 2.0 + 0.6 * forcing
        if pattern == "constant":
            y = np.full_like(t, 2.0)
        if pattern == "memory":
            y = 2 + 0.5 * np.r_[0, np.cumsum((u[:-1] + u[1:]) * np.diff(t))]
        measured = {"y": y.tolist()}
        if targets == 2:
            measured["a"] = (1 + 2 * forcing).tolist()
        rows.append(
            {
                "trajectory_id": f"train_{i:02}",
                "time": t.tolist(),
                "inputs": {"u": u.tolist(), "v": v.tolist()},
                "auxiliaries": {},
                "covariates": {},
                "targets": measured,
            }
        )
    return rows


def run(text, rows):
    return locks.plain(construct.construct(language.interpret(text, rows), rows))


def test_immediate_alternatives_retain_alias_and_use_min_cost():
    result = run(PROMPT + " u or v must influence y.", records(same=True))
    assert len(result["passes"]["y"]) == 1
    assert result["passes"]["y"][0]["status"] == "certified"
    models = result["models"]
    assert len(models) == 2
    assert {m[0]["terms"][0][1][0] for m in models} == {"u", "v"}
    assert all(m[0]["cost"] == 1 for m in models)


def test_hidden_path_and_exclusion_with_equal_initials():
    p = (
        PROMPT + " u must influence y through a hidden state."
        " v cannot influence y. Error bound for y = 1e-7."
    )
    r = records(pattern="memory")
    result = run(p, r)
    assert result["evidence"]["proofs"]
    assert result["models"][0][0]["terms"] == [["linear", ["u"], 0]]
    assert result["models"][0][0]["cost"] == 2
    assert result["passes"]["y"][0]["status"] == "certified"


def test_hard_contradiction_across_same_design():
    r = records()
    a = r[0].copy()
    a["trajectory_id"] = "train_x"
    a["targets"] = {"y": [2.0] + [5.0] * 16}
    r.append(a)
    result = run(PROMPT + " Error bound for y = 0.01.", r)
    assert not result["models"]
    assert result["evidence"]["proofs"][0]["any_of"] == []


def test_extend_only_after_linear_inadequacy_and_restore_product():
    result = run(PROMPT + " Gaussian SD for y = 0.01.", records(pattern="product"))
    assert [v["expanded_vocabulary"] for v in result["passes"]["y"]] == [False, True]
    assert result["models"][0][0]["terms"] == [["product", ["u", "v"], -1]]
    assert result["evidence"]["contrasts"] > 0


def test_public_requirements_survive_observed_coupling():
    result = run(
        "Predict y, a. Use measured initial conditions. a must affect y."
        " u must affect a. Gaussian SD for y = 0.01. Gaussian SD for a = 0.01.",
        records(targets=2),
    )
    model = result["models"][0]
    assert [eq["output"] for eq in model] == ["a", "y"]
    assert Fact("u", "y") in construct.full_graph(model).support({"y"})
    assert model[-1]["terms"] == [["linear", ["a"], -1]]


def test_do_not_hallucinate_terms_on_constant_output():
    rows = records(pattern="constant")
    result = run(PROMPT, rows)
    assert result["models"][0][0]["terms"] == []
    rejected = run(PROMPT + " u must affect y.", rows)
    assert rejected["models"] == []
    assert rejected["passes"]["y"][0]["work"]["inactive_or_domain"] > 0


def test_contradictory_specification_and_implicit_memory():
    result = run(
        PROMPT + " u cannot affect y. u must affect y through memory.", records()
    )
    assert result["passes"] == {}
    assert result["evidence"]["impossible"] == [[["u", "y", "delayed_path"]]]
    rows = records()
    for r in rows:
        r["inputs"]["v"] = [0.0] * 17
    result = run(PROMPT + " u cannot affect y. Gaussian SD for y = 0.01.", rows)
    assert result["evidence"]["excluded"] == [["u", "y", "path"]]
    assert result["passes"] == {}


def test_inactive_drive_and_start():
    from scripts.graph_release.basis import Term

    s = Term("start", ("u",), 1)
    d = Term("difference", ("u",), 1)
    x = Term("linear", ("u",), 1)
    assert not construct.active([d, s], [2.0, 2.0])
    assert not construct.active([d, x], [1.0, -1.0])
    assert construct.active([d, x], [2.0, 1.0])
