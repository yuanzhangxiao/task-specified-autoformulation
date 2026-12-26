"""Causal history repairs must leave the scientific comparison intact."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm

from scripts.competing_hypotheses import grammar, numerics, selection, shared
from tests.test_rivals_grammar import examples
from tests.test_rivals_routes import data


def reversal(idx, x, y):
    task = list(examples())[idx]
    rows = data(task)
    events = [deepcopy(rows[0]) for _ in range(4)]
    for j, item in enumerate(events):
        item["trajectory_id"] = f"train_{j}"
    events[2]["inputs"][x][1] += 1
    events[2]["targets"][y][4] += 1
    events[2]["targets"][y][6] -= 2
    return grammar.compile_program(task), events


@pytest.mark.parametrize(
    "idx,x,y",
    [(3, "b", "force"), (4, "a", "force"), (5, "in1", "field"), (6, "in1", "field")],
)
def test_add_the_same_filter_to_both_classes_without_resurrecting_deleted_edges(
    idx, x, y
):
    p, rows = reversal(idx, x, y)
    extra, review = shared.additions(p, rows[::2])
    assert extra and {s[1:] for s in extra} == {(x, y)}
    assert all(i["action"] in ("already_available", "add_filter") for i in review)
    assert not shared.additions(p, rows[1::2])[0]
    richer = shared.edited(p, extra)
    included = []
    for h, g in zip(p.bank, richer.bank, strict=True):
        assert h.fails == g.fails
        changed = h.graph != g.graph
        assert changed == (
            (h.choice.get("binding", ""), x, y) in extra and (x, y) in h.graph.edges
        )
        if changed:
            included.append(bool(g.fails))
    assert set(included) == {False, True}
    grid = selection.solver(replace(numerics.split(p.task, rows, 0), extra=extra))
    seen = set()
    for h, g in zip(p.bank, richer.bank, strict=True):
        key = (h.graph != g.graph, g.choice.get("binding"), g.choice.get("slow"))
        if key in seen:
            continue
        seen.add(key)
        forecast = next(grid(g.choice))
        assert any("@history/" in k for k in forecast.coefficients) == key[0]


def test_ambiguous_or_inconsistent_driver_never_singles_out_a_path():
    p, rows = reversal(4, "b", "force")
    rows[2]["inputs"]["a"][1] += 1
    assert shared.additions(p, rows)[1][0]["action"] == "ambiguous_source"
    rows[2]["inputs"]["a"] = list(rows[0]["inputs"]["a"])
    rows[3]["targets"]["force"][5] += 6
    assert not shared.additions(p, rows)[0]
    with pytest.raises(ValueError, match="Unsupported"):
        shared.edited(p, frozenset({("", "unsupplied", "force")}))


def test_exact_filter_for_three_distinct_rates_and_linear_ramp():
    task = list(examples())[4]
    rows = data(task)
    for r in rows:
        r["inputs"]["b"] = np.linspace(-0.5, 0.5, 31).tolist()
    f = replace(numerics.split(task, rows, 0), extra=frozenset({("", "b", "force")}))
    (s,) = f.additional("", ("b",), "force", 2, 8)
    system = np.array(
        [
            [-32, 0, 0, 32, 0],
            [1, -2, 0, 0, 0],
            [0, 1, -8, 0, 0],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0],
        ]
    )
    truth = np.array([expm(t * system) @ [0, 0, 0, -0.5, 1] for t in f.time])
    np.testing.assert_allclose(f.twice(s, 2, 8)[0], truth[:, 2], atol=1e-14)
    with pytest.raises(ValueError, match="distinct"):
        f.additional("", ("b",), "force", 2, 2)


def test_revision_uses_only_fitting_pairs_and_preserves_opposing_forecasts(tmp_path):
    from scripts.competing_hypotheses import recheck

    p, rows = reversal(4, "b", "force")
    fold = numerics.split(p.task, rows, 0)
    with pytest.raises(ValueError, match="fitting"):
        recheck.prepare(p, fold, rows)
    result = recheck.experiment(tmp_path, "fixed", 1, p, rows)
    left, right = result["folds"]
    assert left["edit"]["added"] and not right["edit"]["added"]
    assert left["edit"]["changed"]["violating"] > 0
    assert left["edit"]["changed"]["compliant"] > 0
    assert left["aliases"]
    for rivals in left["aliases"].values():
        assert set(rivals) == {"parallel", "supply"}
    moved = deepcopy(rows)
    for r in moved[1::2]:
        for a in r["targets"].values():
            a[1:] = [123] * 30
    a, b = [
        recheck.prepare(p, numerics.split(p.task, x, 0), x[::2]) for x in (rows, moved)
    ]
    assert a[-1] == b[-1]
    assert recheck.matched(*a[:2]) == recheck.matched(*b[:2])
