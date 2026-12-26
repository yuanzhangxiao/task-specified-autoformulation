"""Selection, committed forecasts, descriptive comparison and fail-closed resume."""

import json
from copy import deepcopy

import pytest

from scripts.competing_hypotheses import public, selection
from scripts.competing_hypotheses.grammar import compile_program
from scripts.competing_hypotheses.numerics import split
from scripts.graph_release import locks
from tests.test_rivals_grammar import examples
from tests.test_rivals_routes import data


def test_selection_and_prediction_independent_of_omitted_targets():
    task = list(examples())[1]
    program = compile_program(task)
    rows = data(task)
    other = deepcopy(rows)
    for r in other[1::2]:
        for y in r["targets"].values():
            y[1:] = [99.0] * 30
    a, b = [selection.select(program, split(task, v, 0)) for v in (rows, other)]
    assert a == b
    assert public.score(a, rows) != public.score(b, other)
    with pytest.raises(ValueError, match="order"):
        public.score(a, list(reversed(rows)))
    a["selected"][next(iter(a["selected"]))]["forecast"] = {}
    with pytest.raises(ValueError, match="target"):
        public.score(a, rows)


@pytest.mark.parametrize("idx", [0, 2, 3, 4, 7, 8])
def test_assessment_has_no_empirical_posterior(tmp_path, idx):
    task = list(examples())[idx]
    rows = data(task)
    r = public.task_result(tmp_path, "test", 0, task, rows)
    assert r["assessment"]["probability"] is None
    assert r["assessment"]["status"] == "unresolved"
    assert (
        r["structure"]["arms"]["expanded"]["total"]
        >= r["structure"]["arms"]["deletion"]["total"]
    )
    assert r["scores"]["expanded"]["entire"]["rival"] is not None
    assert len(r["folds"]) == 2
    for a in r["folds"]:
        assert len(a["omitted"]) == 3
        for arm in ["deletion", "expanded"]:
            ref = a["arms"][arm]
            assert not a["selected"][ref["parent"]]["violates"]
            for k, op in ref["against"].items():
                if op["rival"]:
                    changed = a["selected"][op["rival"]]["violates"]
                    assert changed and (k == "entire" or k in changed)
                    assert op["edits"] >= 1
        if idx in (3, 4):
            assert len(a["aliases"]) > 0
            assert all("parallel" in o for o in a["aliases"].values())
            if idx == 4:
                assert all("supply" in o for o in a["aliases"].values())


def test_identifiers_are_not_selection_features():
    task = list(examples())[1]
    mapping = {"north": "southward", "south": "top", "wind": "temp", "move": "xx"}
    rhs = task.model_dump_json()
    for k, v in reversed(list(mapping.items())):
        rhs = rhs.replace('"' + k + '"', '"' + v + '"')
    second = type(task).model_validate(json.loads(rhs))
    first, again = [
        selection.select(compile_program(t), split(t, data(t), 0))
        for t in (task, second)
    ]
    assert first["arms"]["expanded"]["parent"] == again["arms"]["expanded"]["parent"]
    assert first["best_fitting_error"] == again["best_fitting_error"]
    for k, m in first["selected"].items():
        assert again["selected"][k]["forecast"] == {
            mapping[y]: v for y, v in m["forecast"].items()
        }


def test_immutable_per_half_resume(tmp_path, monkeypatch):
    task = next(examples())
    rows = data(task)
    run = public.task_result(tmp_path, "start", 0, task, rows)
    monkeypatch.setattr(public, "select", lambda *args: pytest.fail("Refit on resume"))
    assert locks.plain(run) == locks.plain(
        public.task_result(tmp_path, "start", 0, task, rows)
    )
    with pytest.raises(ValueError, match="Checkpoint"):
        public.task_result(tmp_path, "changed", 0, task, rows)
    with pytest.raises(ValueError, match="identifier"):
        public.packet(tmp_path, "../test", {})


def test_simplicity_breaks_only_numerical_ties():
    a = selection.Fit("a", 1, 0.01, (2, 5, 3), {})
    b = selection.Fit("b", 1, 0.01 + 1e-12, (1, 4, 2), {})
    c = selection.Fit("c", 1, 0.01 + 1e-4, (0, 0, 0), {})
    assert selection.best([b, c, a]) == b
    assert selection.best([a, c]) == a
    assert selection.best([]) is None


def test_nearest_domain_safe_choice_skips_unsafe_neighbors():
    p = compile_program(list(examples())[1])
    states = [h for h in p.bank if h.base]
    root = next(h for h in states if not h.fails)

    def edits(x):
        return sum(v != root.choice[u] for u, v in x.choice.items())

    other = max((h for h in states if h.fails), key=edits)
    assert edits(other) > 1
    pool = {
        h.key: [
            selection.Fit(
                h.key, 0, 0.2, (1, 1, 1), {} if h in (root, other) else {"x": -1.0}
            )
        ]
        for h in states
    }
    report, _ = selection.arm(p, states, pool, clean=True)
    assert report["against"]["entire"]["closest"] == other.key + "_0"
    assert report["against"]["entire"]["edits"] == edits(other)
