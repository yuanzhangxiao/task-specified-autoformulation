"""Complete designs are isolated from held observations and arbitrary labels."""

from copy import deepcopy
from dataclasses import replace

import pytest

from scripts.graph_completion.blocks import Split, assignment, complement
from scripts.independent_verifier.training import Training
from tests.test_protected_functions_routes import matched_problem


def make():
    p, _, _ = matched_problem()
    raw = deepcopy(p.data.rows)
    for i, r in enumerate(raw):
        r["targets"]["position"][0] = 0.1 * (i // 2)
    return replace(p, data=Training.prepare(p.data.brief, raw))


def test_groups_complement_and_label_independence():
    p = make()
    folds = assignment(p.data)
    assert sorted(sorted(v.omit) for v in folds) == [[0, 1], [2, 3], [4, 5]]
    changed = deepcopy(p.data.rows)
    for i, r in enumerate(changed):
        r["trajectory_id"] = "train_" + str(1000 - i)
    changed[0]["targets"]["position"][-1] = 100000.0
    q = replace(p, data=Training.prepare(p.data.brief, changed))
    assert assignment(q.data) == folds
    a = next(v for v in folds if 0 in v.omit)
    orig = complement(p, a)
    assert orig.data.data.info == complement(q, a).data.data.info != q.data.data.info
    assert len(orig.context.observations.values) == 4
    rev = replace(p, data=Training.prepare(p.data.brief, list(reversed(changed))))
    assert [tuple(5 - i for i in v.omit) for v in assignment(rev.data)] == [
        v.omit for v in folds
    ]


def test_no_fake_replication_and_duplicate_commands():
    p, _, _ = matched_problem()
    assert assignment(p.data) == []
    q = make()
    raw = deepcopy(q.data.rows)
    for part in ("inputs", "auxiliaries"):
        raw[0][part] = raw[-1][part]
    assert assignment(Training.prepare(q.data.brief, raw)) == []
    with pytest.raises(ValueError, match="disjoint"):
        complement(q, Split((0, 1), (1, 2, 3, 4, 5)))
