"""Offline tests for the transfer interface and parser."""

import json
from pathlib import Path

import pytest

from scripts.shape_arguments import public_packets
from tests.test_curve_family_experiment import setup
from tests.test_prompt_20b_transport import reply, run


def test_transfer_request_integrity(tmp_path, monkeypatch):
    box = setup()
    monkeypatch.setattr(
        public_packets.prepare,
        "check",
        lambda _: {
            "artifact_sha256": "fixture",
            "tasks": {
                "renamed": {"status": "eligible", "label": "e00", "snapshot": "x"},
                "nonterminal": {"status": "ineligible"},
            },
        },
    )
    monkeypatch.setattr(public_packets.prepare, "snapshot", lambda *_: box)
    evidence = {"argument_order": list(box["slots"])[:2], "dependency_clues": {}}
    monkeypatch.setattr(public_packets.proposals, "describe", lambda _: evidence)
    assert public_packets.freeze(tmp_path, Path("fake"))["total"] == 2
    with pytest.raises(ValueError, match="Missing"):
        public_packets.load(tmp_path, Path("fake"), replies=True)

    def answer(_, body):
        prompt, data = body["messages"]
        assert "adjustable output gains" in prompt["content"]
        assert "renamed" not in data["content"] and "snapshot" not in data["content"]
        assert json.loads(data["content"])["argument_order"] == list(box["slots"])[:2]
        return reply(body, '{"first":"atan(T)","second":"cos(T)","third":"T**2"}')

    run(tmp_path / "20b", answer)
    _, records = public_packets.load(tmp_path, Path("fake"), replies=True)
    assert list(records) == ["e00"]
    assert records["e00"]["reply"]["forms"][-1] == "T**2"


def test_parent_step_derivative_is_exact_for_frozen_trajectory():
    import numpy as np

    from scripts.curve_families import parents, tangent
    from scripts.shape_arguments import bridge

    box = setup()
    model = parents.engine(box["case"], box["case"]["spec"], 4)
    steps = tangent.stages(model, ["y", "d"])
    a, b = bridge.propagation(steps)
    y, d = steps.levels.T
    direct = steps.columns(["sin(y)*d"])[:, 0]
    local = np.sum((np.sin(y) * d).reshape(b.shape) * b, axis=1)
    previous = np.roll(direct, 1)
    previous[np.cumsum([0, *steps.sizes[:-1]]) // steps.parts] = 0.0
    np.testing.assert_allclose(previous * a + local, direct, atol=1e-12)
    selected = bridge.bank(box, ("y", "d"))
    best = selected.rank("sin(T)")["ranking"][0]
    assert bridge.best_probes(selected, "sin(T)", best["template"])[0][
        0
    ] == pytest.approx(best["score"])


@pytest.mark.parametrize(
    "text,params",
    [
        ("(1+(A*X*Y)**2)**(-0.5)", [2.0]),
        ("cos(A*X+B*Y)", [1.0, -0.5]),
        ("log1p((A*X+B*Y)**2)", [1.5, 1.0]),
        ("exp(-(A*X/(1+B**2*Y**2))**2)", [-1.0, 2.0]),
    ],
)
def test_bounded_translation_matches_parser(text, params):
    import casadi as ca
    import numpy as np

    from autoformalism.expressions.parser import RestrictedParser
    from autoformalism.fitting.casadi_initializer import _translate
    from scripts.open_expansion import formula
    from scripts.shape_arguments import export

    slots = setup()["slots"]
    pair = ("d", "y")
    expr = export.emit(text, params, pair, slots)
    inputs = ca.SX.sym("x", 2)
    env = dict(zip(pair, ca.vertsplit(inputs), strict=True))
    parsed = RestrictedParser().parse(expr, location="new")
    fn = ca.Function("trial", [inputs], [_translate(ca, parsed, env)])
    raw = np.random.default_rng(13).uniform(-1, 1, (2, 68))
    x, y = (
        np.tanh((v - slots[k]["center"]) / slots[k]["scale"])
        for k, v in zip(pair, raw, strict=True)
    )
    form = formula.compile_form(text)
    arr = form.values(x, y, params) - form.values(0, 0, params)
    np.testing.assert_allclose(np.array(fn.map(len(x))(raw)).ravel(), arr, atol=1e-10)
    for s in ("atan(X)", "1/(1-X**2)", "log(Y)", "X**(-1/2)", "exp(12*X)"):
        with pytest.raises(ValueError):
            export.emit(s, [], pair, slots)


def test_protected_transfer_budget_and_resume(tmp_path):
    from scripts.shape_arguments import transfer

    example = {
        "box": setup(),
        "evidence": {"argument_order": ["d", "y"]},
        "reply": {"forms": ["tanh(T)", "cos(T)", "unregistered(T)"]},
    }
    result = transfer.rank(example)
    assert len(result["menus"]["lm_shape"]) == 6
    assert result["menus"]["lm_shape"][2]["state"] == "unavailable"
    seq = transfer.improve(tmp_path, "protocol", example, result)
    assert all(
        r["nmse"] <= seq["refit"] <= seq["parent"] and r["starts"] <= 12
        for r in seq["arms"].values()
    )
    assert transfer.improve(tmp_path, "protocol", example, result) == seq


def test_masked_replay_and_preservation(tmp_path):
    from scripts.shape_arguments import transfer, transfer_review

    box = setup()
    record = {
        "name": "independent",
        "box": box,
        "reply": {"forms": [], "status": "invalid"},
        "evidence": {"argument_order": ["u", "d"]},
    }
    no_slot = {"state": "unavailable"}
    record["rank"] = {
        "pair": ["u", "d"],
        "menus": {m: [no_slot] * 6 for m in transfer.ARMS},
    }
    record["fit"] = transfer.improve(tmp_path, "trial", record, record["rank"])
    row = transfer_review._one(tmp_path, record)
    summary = transfer_review.summarize({"e00": row, "e01": row})
    assert summary["panels"] == 1
    assert summary["methods"]["lm_fixed"]["masked_replays"] == 2 * len(
        box["case"]["rows"]
    )
    assert row["scores"]["lm_fixed"]["nmse"] == row["scores"]["refit"]["nmse"]
