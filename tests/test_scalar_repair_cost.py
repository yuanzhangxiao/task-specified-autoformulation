"""Distances against an independent graph of every edit on a small grammar."""

from collections import defaultdict, deque
from itertools import combinations

import numpy as np
import pytest

from autoformalism.research.public_signal_equations import Term, _compile
from autoformalism.research.scalar_repair_cost import minimum_scalar_edits


def _projection(terms, names):
    matrix = _compile(terms, "T", names)
    projector = matrix @ np.linalg.pinv(matrix)
    return tuple(np.round(projector, 8).flat)


def _unpack(terms):
    return tuple(Term(t["kind"], tuple(t["channels"])) for t in terms)


def _check_path(start, end, receipt, names):
    current = _projection(start, names)
    charged = 0
    for op in receipt["operations"]:
        before, after = _unpack(op["before"]), _unpack(op["after"])
        assert _projection(before, names) == current
        current = _projection(after, names)
        if op["operation"] == "rebase":
            assert _projection(before, names) == current
            assert op["cost"] == 0
        else:
            (term,) = _unpack([op["term"]])
            if op["operation"] == "add":
                assert set(before) | {term} == set(after)
            else:
                assert op["operation"] == "remove"
                assert set(before) - {term} == set(after)
            assert _projection(before, names) != current
            assert op["cost"] == 1
        charged += op["cost"]
    assert current == _projection(end, names)
    assert receipt["cost"] == charged


def test_all_distances_match_independent_breadth_first_search():
    # Construct edges by literal addition of one column to every subset,
    # collapsing equal spaces using numerical projection on these small matrices.
    const = Term("constant", ())
    x, y = (Term("level", (n,)) for n in ("a", "b"))
    grammar = (const, x, y, Term("contrast", ("a", "b")), Term("increment", ("a",)))
    names = ["a", "b"]
    keys = {}
    for size in range(len(grammar) + 1):
        for subset in combinations(grammar, size):
            keys[frozenset(subset)] = _projection(subset, names)
    reps = {k: tuple(t for t in grammar if t in subset) for subset, k in keys.items()}
    adjacent = defaultdict(set)
    for subset, k in keys.items():
        for t in set(grammar) - subset:
            neighbor = keys[subset | {t}]
            adjacent[k].add(neighbor)
            adjacent[neighbor].add(k)
    for source, a in reps.items():
        distances = {source: 0}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for other in adjacent[node] - distances.keys():
                distances[other] = distances[node] + 1
                queue.append(other)
        for target, b in reps.items():
            result = minimum_scalar_edits(a, b)
            assert result["cost"] == distances[target]
            _check_path(a, b, result, names)


def test_shortest_path_through_union_with_no_primitive_in_intersection():
    def difference(i, j):
        return Term("contrast", (i, j))

    # The common direction a-b-c+d cannot itself be named by a primitive.
    a = (difference("a", "b"), difference("c", "d"))
    b = (difference("a", "c"), difference("b", "d"))
    result = minimum_scalar_edits(a, b)
    assert (result["union_rank"], result["intersection_rank"]) == (3, 1)
    assert result["cost"] == 2
    assert [op["operation"] for op in result["operations"]] == [
        "add",
        "rebase",
        "remove",
    ]
    assert result == minimum_scalar_edits(a[::-1], b[::-1])
    _check_path(a, b, result, ["a", "b", "c", "d"])


def test_duplicate_coefficients_and_reversed_contrast_are_free_to_rebase():
    u = Term("increment", ("u",))
    xy, yx = Term("contrast", ("x", "y")), Term("contrast", ("y", "x"))
    start = (u, u, xy)
    end = (yx, u)
    result = minimum_scalar_edits(start, end)
    assert result["cost"] == 0
    assert result["parent_rank"] == result["candidate_rank"] == 2
    _check_path(start, end, result, ["u", "x", "y"])


@pytest.mark.parametrize(
    "invalid",
    [
        [Term("product", ("x", "y"))],
        [Term("level", ("",))],
        [Term("increment", ())],
        [Term("contrast", ("x", "x"))],
        [Term("constant", ("x",))],
        [{"kind": "level", "channels": ["x"]}],
        "",
    ],
)
def test_invalid_or_out_of_grammar_support(invalid):
    with pytest.raises(ValueError):
        minimum_scalar_edits((), invalid)
