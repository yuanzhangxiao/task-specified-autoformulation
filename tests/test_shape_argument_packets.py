"""Verify the split, the measured training requests and untrusted function handling."""

from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.open_expansion import formula
from scripts.shape_arguments import operations, packets, panel
from tests.test_prompt_20b_transport import reply, run


def test_independent_functions_and_shared_schedules():
    laws = panel.draw()
    assert len(laws) == 96
    rng = np.random.default_rng(273)
    x, y = rng.uniform(-1, 1, (2, 31))
    for k in range(0, len(laws), 4):
        block = laws[k : k + 4]
        assert {law.group for law in block} == set(panel.GROUPS)
        assert len({law.operation() for law in block}) == 1
        for law in block:
            shape = formula.compile_form(law.form())
            np.testing.assert_allclose(
                shape.values(x, y, law.parameters()), law.raw(x, y)
            )
    rows = [panel.simulate(i) for i in range(4)]
    assert all(row[0]["inputs"] == rows[0][0]["inputs"] for row in rows)
    assert len({str(row[0]["targets"]) for row in rows}) == 4
    assert len(rows[0]) == 10
    assert rows[0][0]["inputs"] != panel.simulate(0, forecast=True)[0]["inputs"]


def test_operation_binding_and_rejection():
    assert operations.bind("arctan", "A*X+B*Y") == "arctan((A*X+B*Y))"
    assert operations.bind("h(T)=T**2", "A*X*Y") == "(A*X*Y)**2"
    assert operations.bind("T/(1+C*T^2)", "A*X").count("(A*X)") == 2
    for illegal in ["secret(T)", "T*A", "Y", "T+X", "T;T", "T.real", "T[0]", "T" * 600]:
        with pytest.raises(ValueError):
            operations.normalize(illegal)
    with pytest.raises(ValueError, match="three"):
        operations.bind("cos(C*T)", "A*X+B*Y+C*X*Y")


def _respond(_, body):
    data = json.loads(body["messages"][1]["content"])
    assert "available_families" not in data
    assert "surface" in data
    assert not ({"case", "block", "operation", "group", "seed"} & data.keys())
    assert "case-" not in str(data) and "train_" not in str(data)
    if body["seed"] == 101:
        return reply(body, "", "length")
    return reply(
        body, json.dumps({"first": "T**2", "second": "sin(T)", "third": "atan(T)"})
    )


def test_requests_resume_and_tamper(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "N", 4)
    root = tmp_path / "prompts"
    saved = packets.freeze(root)
    assert packets.freeze(root) == saved
    with pytest.raises(ValueError, match="Incomplete"):
        packets.read(root, replies=True)
    for slug, _ in packets.assignment():
        run(root / slug / "20b", _respond)
        run(root / slug / "20b", lambda *_: pytest.fail("Uncached request"))
    cases = packets.read(root, replies=True)[1]
    assert len(cases) == 4 and all(len(c["draws"]) == 3 for c in cases.values())
    calls = {d["seed"]: d for c in cases.values() for d in c["draws"].values()}
    assert calls[101]["forms"] == [] and calls[100]["forms"][0] == "T**2"
    path = root / "case-000.json"
    path.write_text(path.read_text().replace("train_000", "train_994"))
    with pytest.raises(ValueError, match="digest"):
        packets.read(root, replies=True)
