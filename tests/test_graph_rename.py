"""Label-order stress test invariants."""

from copy import deepcopy

import pytest

from scripts.graph_rename.fit import rename


def task():
    return "- a(t), aa(t), a1(t). Data", [
        {
            "targets": {"a": [1], "aa": [2]},
            "inputs": {"a1": [3]},
            "auxiliaries": {},
            "covariates": {},
        }
    ]


def test_replace_tokens_once_preserving_data_and_ordinals():
    prompt, rows = task()
    before = deepcopy(rows)
    alternate, data, mapping = rename(prompt, rows)
    assert rows == before
    assert alternate.endswith(" Data")
    assert [mapping[k] for k in sorted(mapping)] == sorted(
        mapping.values(), reverse=True
    )
    assert list(data[0]["targets"].values()) == [[1], [2]]
    assert data[0]["inputs"] == {mapping["a1"]: [3]}


def test_new_labels_must_be_distinct_and_bound():
    prompt, rows = task()
    with pytest.raises(ValueError, match="Collision"):
        rename(prompt + " sym00000", rows)
    with pytest.raises(ValueError, match="declaration"):
        rename("a(t), aa(t)", rows)
    bad = deepcopy(rows)
    del bad[0]["targets"]["aa"]
    with pytest.raises(ValueError, match="Role"):
        rename(prompt, rows + bad)
    rows[0]["auxiliaries"]["a"] = [4]
    with pytest.raises(ValueError, match="distinct"):
        rename(prompt, rows)


def test_compare_checks_keys_and_numerical_paths():
    from scripts.graph_rename.compare import ARMS, compare

    def report(k, p):
        return {
            "methods": dict.fromkeys(ARMS, "graph"),
            "attempts": {"graph": {"predicted": {k: p}}},
        }

    a, b = report("a", [0, 0, 1]), report("z", [0, 1, 1])
    names = {"a": "z"}
    assert compare(a, b, names, {"a": 2})["selected"]["max_sd"] == 0.5
    for bad in [
        report("z", [0, 1]),
        report("q", [0, 1, 1]),
        report("z", [0, 1, float("inf")]),
    ]:
        with pytest.raises(ValueError):
            compare(a, bad, names, {"a": 2})
