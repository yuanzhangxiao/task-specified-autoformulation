"""Test matched budgets, name independence and training stage isolation."""

from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.curve_families import positive
from scripts.open_expansion import profile
from scripts.shape_arguments import fitting, packets, panel, policies, run, screen
from tests.test_prompt_20b_transport import run as provide
from tests.test_shape_argument_packets import _respond


def test_transfers_without_names_and_failures_cost_slots():
    info = packets.snapshot(0, positive.make("linear")["case"])
    other = deepcopy(info)
    trans = {"u": "left_port", "v": "right_port"}
    box = other["box"]
    box["slots"] = {trans[k]: v for k, v in box["slots"].items()}
    other["evidence"]["argument_order"] = [
        trans[k] for k in info["evidence"]["argument_order"]
    ]
    case = box["case"]
    case["contract"]["external_inputs"] = list(trans.values())
    case["target"] = "current"
    for row in case["rows"]:
        row["inputs"] = {trans[k]: v for k, v in row["inputs"].items()}
        row["targets"] = {"current": row["targets"]["y"]}
    operations = {
        "0": {"lm": ["sin(T)", "atan(T)", "abc(T)"], **{k: [] for k in policies.NULLS}}
    }
    plans = [policies.assign(d, operations, 7) for d in (info, other)]
    assert plans[0]["draws"] == plans[1]["draws"]
    a = plans[0]["draws"]["0"]
    assert all(len(slots) == 6 for slots in a.values())
    assert a["lm_shape"][2]["status"] == "unknown_operation"
    assert a["lm_shape"][5]["family"] is None
    assert [v["template"] for v in a["lm_fixed"][::3]] == list(screen.FIXED)
    assert len({v["template"] for v in a["lm_random"][::3]}) == 2
    assert a["combined"] == a["preset_shape"][:3] + a["lm_shape"][:3]
    fits = [fitting.fit(d, p) for d, p in zip((info, other), plans, strict=True)]
    for method, r in fits[0]["draws"]["0"].items():
        assert r["evaluations"] <= 6 * profile.BUDGET
        assert r["winner"]["loss"] == fits[1]["draws"]["0"][method]["winner"]["loss"]
        assert r["winner"]["loss"] <= fits[0]["starting"]["winner"]["loss"] + 1.1e-12
    assert fits[0]["draws"]["0"]["lm_shape"]["used"] == 4
    assert fits[0]["draws"]["0"][policies.NULLS[0]]["used"] == 0


def test_negative_control_is_a_balanced_permutation():
    for seed in run.SHUFFLE_SEEDS:
        perm = policies.permute(96, 4, seed)
        assert sorted(perm) == list(range(96))
        assert all(i // 4 != j // 4 for i, j in enumerate(perm))
    with pytest.raises(ValueError):
        policies.permute(4, 4, 1)


def _mock_study(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "N", 4)
    monkeypatch.setattr(panel, "GROUPS", ("pilot", "control"))
    # The mock study uses synthetic parent controls unrelated to the evaluation laws.
    from tests.test_open_expansion_study import _control

    monkeypatch.setattr(packets, "snapshot", _control)
    path = tmp_path / "prompts"
    packets.freeze(path)
    for slug, _ in packets.assignment():
        provide(path / slug / "20b", _respond)


def test_end_to_end_freeze_resume_and_tamper(tmp_path, monkeypatch):
    _mock_study(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError):
        run.execute(tmp_path, stage="fit")
    rank, _ = run.execute(tmp_path, stage="rank", workers=2)
    assert rank == run.execute(tmp_path, stage="rank")[0]
    trained, _ = run.execute(tmp_path, stage="fit", workers=2)
    assert trained == run.execute(tmp_path)[0]
    path = tmp_path / "rank" / "case-000.json"
    path.write_text(path.read_text().replace("sin(T)", "cos(T)"))
    with pytest.raises(ValueError, match="digest"):
        run.execute(tmp_path)


def test_poles_between_nodes_and_separate_events():
    from scripts.open_expansion import design
    from scripts.shape_arguments import validity

    def grid(*pairs):
        return design.build(
            [{"time": [0, 1], "inputs": {"p": list(x), "q": [0, 0]}} for x in pairs],
            ("p", "q"),
            {k: {"center": 0, "scale": 1} for k in ("p", "q")},
            0,
            1,
        )

    def term(text):
        return {
            "family": text,
            "arguments": ["p", "q"],
            "scales": [1.0, 1.0],
            "theta": [],
        }

    for s in ("1/X", "tan(4*X)", "X**(-1.5)", "gamma(X-1)", "gammaln(X)", "digamma(X)"):
        assert validity.witness(grid((-0.8, 0.8)), term(s))
    assert not validity.witness(grid((0.01, 0.9), (-0.9, -0.01)), term("X**(-2)"))
    assert not validity.witness(grid((-0.8, 0.8)), term("1/(1+X**2)"))
