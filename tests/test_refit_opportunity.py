"""The same objective, competition and scope must hold on both sides."""

from dataclasses import replace
from statistics import fmean

import pytest

from scripts.refit_opportunity import Screen, decide
from tests.test_history_certificate import _row, _spec
from tests.test_nonlinear_rollout import _event, _system


def panel(w=3.0, y=1.0, steps=2):
    s = _spec()
    g, f = s["graph"], s["formula"]
    g["variable_types"]["w"] = "algebraic"
    g["sources"]["w"] = ["u"]
    f["equations"]["w"] = "d*u"
    f["parameters"].update(d=w, b=y)
    rows = [_row(i, [1] * n, [0] + [i] * (n - 1)) for i, n in enumerate((4, 4))]
    for r in rows:
        r["targets"]["w"] = [100] + [1] * (len(r["time"]) - 1)
    return Screen(s, rows, {"y": 1.0, "w": 1.0}, steps)


def test_combine_different_outputs_but_never_double_count():
    q = panel()
    assert q.losses["w"] == pytest.approx(4)  # Drop t=0, average events.
    assert q.reach["a"] == ["y"]  # Zero at start, still reachable.
    assert q.reach["k"] == ["y"]  # Latent initialization.
    block = q.bound(["b"])
    assert block["unchanged"] == ["w"]
    assert block["graph_floor"] == pytest.approx(2.0)
    assert q.proofs["by_target"]["y"]["shared"] == pytest.approx(0.25)
    assert q.proofs["by_target"]["y"]["history"] == pytest.approx(0.25)
    assert block["floor"] == pytest.approx(2.125)
    # Neither of the two separate tests rules out this block.
    other = panel(w=2.90, y=0).incumbent("fit", eligible=True)
    assert block["graph_floor"] < other.loss < block["floor"]
    assert decide(block, other, competition="fit", nmse_only=True)["exclude"]
    broad = q.bound(list(q.initial))
    assert not decide(broad, other, competition="fit", nmse_only=True)["exclude"]
    assert fmean(q.score(q.initial | {"d": 1}).values()) < other.loss


def test_interval_applies_only_to_the_exact_box_and_grid():
    q = panel()
    p = q.initial
    box = {k: (v, v) for k, v in p.items()} | {"d": (2.9, 3.1)}
    bounded = q.bound(["d"], box=box)
    free = q.bound(["d"])
    assert bounded["floor"] > free["floor"]
    for d in (2.9, 3, 3.1):
        assert bounded["floor"] <= fmean(q.score(p | {"d": d}).values())
    better = panel(w=1.25)
    incumbent = better.incumbent("fit", eligible=True)
    assert decide(bounded, incumbent, competition="fit", nmse_only=True)["exclude"]
    assert not decide(free, incumbent, competition="fit", nmse_only=True)["exclude"]
    assert bounded["scope_sha256"] != free["scope_sha256"]
    with pytest.raises(ValueError, match="scope changed"):
        decide(bounded | {"box": None}, incumbent, competition="fit", nmse_only=True)
    assert decide(bounded, incumbent, competition="fit")["reason"] == "other_goals"
    for alt in (
        panel(steps=4),
        Screen(q.spec, q.rows, {"y": 1, "w": 2}, 2),
        Screen(q.spec, q.rows[:1], q.scales, 2),
    ):
        assert (
            decide(
                bounded,
                alt.incumbent("fit", eligible=True),
                competition="fit",
                nmse_only=True,
            )["reason"]
            == "incomparable"
        )
    assert (
        decide(bounded, incumbent, competition="other", nmse_only=True)["reason"]
        == "incomparable"
    )
    assert not decide(
        bounded,
        better.incumbent("fit", eligible=False),
        competition="fit",
        nmse_only=True,
    )["exclude"]
    for delta in (0, -1e-10):
        assert not decide(
            bounded,
            replace(incumbent, loss=bounded["floor"] + delta),
            competition="fit",
            nmse_only=True,
        )["exclude"]


def test_linked_initializers_use_valid_subset_of_proofs():
    q = Screen(_system(), [_event(1, 5), _event(2, 8)], {"y": 2}, 3)
    assert q.reach["c"] == ["y"]
    assert set(q.proofs["by_target"]["y"]) == {"flux"}
    box = {k: (v - 0.01, v + 0.01) for k, v in q.initial.items()}
    b = q.bound(list(box), box=box)
    assert b["floor"] <= q.loss


def test_reject_malformed_contract_or_scope():
    q = panel()
    with pytest.raises(ValueError, match="scales"):
        Screen(q.spec, q.rows, {"y": 1}, 2)
    with pytest.raises(ValueError, match="train"):
        Screen(q.spec, [q.rows[0] | {"trajectory_id": "validation_x"}], q.scales, 2)
    with pytest.raises(ValueError, match="free"):
        q.bound(["b", "b"])
    with pytest.raises(ValueError, match="Incomplete"):
        q.bound(["b"], box={"b": (0, 2)})
    for bad in ({"d": (0, 4)}, {"b": (2, 3)}, {"b": (0, float("inf"))}):
        with pytest.raises(ValueError, match="contradicts"):
            q.bound(["b"], box={k: (v, v) for k, v in q.initial.items()} | bad)
    with pytest.raises(ValueError, match="parameter"):
        q.score({"b": 1})
