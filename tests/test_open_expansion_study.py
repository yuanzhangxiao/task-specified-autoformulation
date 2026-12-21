"""Exercise the blind study with offline fake calls and independent control data."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.curve_families import positive
from scripts.equal_expansion import panel, study
from scripts.open_expansion import experiment, proposals, search, simulator
from scripts.open_expansion.formula import compile_form
from tests.test_prompt_20b_transport import reply, run


def _control(index, template):
    rows, _ = positive.simulate("product", 240 + index, 4)
    box = study.prepare_parent(template, rows, positive.RATE)
    return {"box": box, "evidence": proposals.describe(box)}


def _provide(_, body):
    payload = json.loads(body["messages"][1]["content"])
    assert set(payload) == {
        "dependency_clues",
        "argument_order",
        "surface",
        "output",
        "differential_equations",
        "available_sources",
        "available_families",
        "training_evidence",
        "public_request",
    }
    assert "case-" not in str(payload) and "train_" not in str(payload)
    if body["seed"] == 101:
        return reply(body, "", "length")
    return reply(
        body,
        json.dumps(
            {"first": "atan(A*X+B*Y)", "second": "unavailable(X)", "third": "X**2*Y"}
        ),
    )


def test_transport_drivers_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "N", 3)
    monkeypatch.setattr(simulator, "N_BLOCKS", 1)
    monkeypatch.setattr(experiment, "snapshot", _control)
    root = tmp_path / "prompts"
    saved = experiment.freeze(root)
    assert experiment.freeze(root) == saved
    with pytest.raises(ValueError, match="Incomplete"):
        experiment.read(root, replies=True)
    for slug, _ in study.batches():
        run(root / slug / "20b", _provide)
        run(root / slug / "20b", lambda *_: pytest.fail("Uncached LLM call"))
    records = experiment.read(root, replies=True)[1]
    assert len(records) == 3
    calls = {v["seed"]: v for r in records.values() for v in r["draws"].values()}
    assert calls[101]["forms"] == [] and calls[100]["forms"][0].startswith("atan")
    # Tiny offline fit for the checkpoint and measured-budget path.
    monkeypatch.setattr(search, "BLOCKS", 2)
    info = records["case-000"]
    args = (tmp_path / "fits", "local-id", "case-000", info)
    assert experiment._fit(args) == experiment._fit(args)
    monkeypatch.setattr(search, "BLOCKS", 25)
    path = root / "case-000.json"
    path.write_text(path.read_text().replace("train_000", "train_887"))
    with pytest.raises(ValueError, match="digest"):
        experiment.read(root, replies=True)


def test_no_channel_names_in_policy():
    info = _control(0, positive.make("linear")["case"])
    other = deepcopy(info)
    trans = {"u": "north", "v": "east"}

    def keys(d):
        return {trans[k]: v for k, v in d.items()}

    box = other["box"]
    box["slots"] = keys(box["slots"])
    case = box["case"]
    case["contract"]["external_inputs"] = list(trans.values())
    for row in case["rows"]:
        row["inputs"] = keys(row["inputs"])
    other["evidence"]["argument_order"] = [
        trans[k] for k in info["evidence"]["argument_order"]
    ]
    m, n = [search.Training.make(r) for r in (info, other)]
    np.testing.assert_array_equal(m.starter, n.starter)
    assert np.shape(m.starter)[1] == 48
    forms = ["atan(A*X+B*Y)", "sin(X*Y)", "X/(1+B*Y**2)"]
    result = search.run_block(m, "combined", forms)
    assert result["subsets"] == 26290
    assert result["winner"]["loss"] < 1e-18
    assert (
        search.run_block(n, "combined", forms)["winner"]["loss"]
        == result["winner"]["loss"]
    )
    fail = search.run_block(n, "20b", [])
    assert fail["subsets"] == 18473 and fail["winner"]["loss"] < 1e-18
    with pytest.raises(ValueError):
        search.roster("20b", ["X"])


def test_budget_and_choice():
    def block(method, n):
        return {
            "block": n,
            "method": method,
            "cpu": 1.0,
            "winner": {"loss": 1 / (n + 1)},
            "old": {},
            "common": {},
        }

    ds = [block("deterministic", j) for j in range(search.BLOCKS)]
    llm, both = block("20b", 0), block("combined", 0)
    r = search.compare(ds, llm, both, 2.4)
    assert r["blocks"] == 3 and r["models"]["time"]["loss"] == 1 / 3
    assert r["models"]["full"]["loss"] == 1 / 25 and r["cpu_used"] <= r["allowance"]
    with pytest.raises(ValueError):
        search.compare(ds, llm, both, -1.0)
    with pytest.raises(ValueError):
        search.compare(ds[::-1], llm, both, 1.0)


@pytest.mark.parametrize("group", simulator.GROUPS)
def test_formula_evaluator_and_generic_proposal_agree(group):
    x, y = np.array([-0.41, 0.32]), np.array([-0.16, 0.15])
    for j in range(12):
        law = simulator.Law(0, group, j % 3, j // 3, 1.72, -2.15, 0.43)
        f = compile_form(law.form())
        np.testing.assert_allclose(f.values(x, y, law.parameters()), law.raw(x, y))
        assert f.old_operations() == (group != "operation")


def test_centering_and_direct_recheck(monkeypatch):
    train = search.Training.make(_control(0, positive.make("linear")["case"]))
    result = search.run_block(train, "deterministic", [])
    for r in result["offers"]:
        if r["status"] == "fitted":
            from scripts.open_expansion.design import rate

            assert abs(rate(r, train.problem.design.inputs).mean()) < 1e-10
    original = search.subsets.losses

    def perturb(*args):
        losses = original(*args)
        losses[()] = -1.0
        return losses

    monkeypatch.setattr(search.subsets, "losses", perturb)
    checked = search.joint(train, result["offers"])
    assert checked["direct_recheck"]
    assert checked["winner"]["loss"] == pytest.approx(
        result["winner"]["loss"], abs=1e-12
    )
