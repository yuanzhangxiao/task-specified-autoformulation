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


def test_error_on_changed_labels_omits_known_start():
    from scripts.graph_rename.omissions import measured

    rows = {"targets": {"x": [4.0, 3.0, 0.0]}}
    v = {
        "methods": {"selected": "compact"},
        "attempts": {
            "compact": {
                "status": "forecast",
                "predicted": {"new": [1.0, 5.0, 2.0]},
                "warnings": [],
            }
        },
    }
    assert measured(rows, v, {"x": 2.0}, "selected", {"x": "new"}) == 1.0
    v["attempts"]["compact"]["status"] = "failed"
    with pytest.raises(ValueError, match="Incomplete"):
        measured(rows, v, {"x": 2.0}, "selected", {"x": "new"})


def test_issue_has_only_omitted_designs_and_requires_the_same_choice(
    tmp_path, monkeypatch
):
    from autoformalism.rebuttal.prefit_replay import sealed_read
    from autoformalism.staged_topology import content_hash
    from scripts.graph_rename import omissions as om

    example = {
        "trajectory_id": "train_1",
        "time": [0, 1],
        "inputs": {"a": [3, 3]},
        "covariates": {},
        "auxiliaries": {},
        "targets": {"b": [3, 22]},
    }
    rows = [example, example | {"trajectory_id": "train_2"}]
    monkeypatch.setattr(om.fit, "public", lambda p: ("", rows, {"names": {"old": "a"}}))

    def predict(folder, designs):
        assert designs == [
            {
                "time": [0, 1],
                "initial": {"b": 3},
                "inputs": {"a": [3, 3]},
                "covariates": {},
                "auxiliaries": {},
            }
        ]
        return {"choice": "saved", "forecasts": [{}]}

    monkeypatch.setattr(om.bindings, "predict", predict)
    model = {"mapping": {"old": "a"}, "choice": "saved"}
    key, digest = om.issue(tmp_path, "job", None, {"omit": ["train_2"]}, model)
    assert key == "job"
    receipt = sealed_read(tmp_path / "forecast.json")
    assert digest == receipt["artifact_sha256"] and receipt["ids"] == ["train_2"]
    assert receipt["requests"] == content_hash({"train_2": om.inputs(example)})
    with pytest.raises(ValueError, match="decision"):
        om.issue(
            tmp_path, "job", None, {"omit": ["train_1"]}, model | {"choice": "mismatch"}
        )
    with pytest.raises(ValueError, match="Unmatched"):
        om.issue(tmp_path, "job", None, {"omit": ["train_3"]}, model)
