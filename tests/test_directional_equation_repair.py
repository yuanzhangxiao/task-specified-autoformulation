"""Fitted-source constraints, training-only edits and exact coupled replay."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import directional_equation_repair as repair
from autoformalism.research import freeze_candidates as fc


def term(kind, channels, gain):
    return {"kind": kind, "channels": channels, "coefficient": gain}


@pytest.fixture
def training():
    parent = {
        "fitted": True,
        "targets": ["a", "b"],
        "supplied": ["u", "v", "w"],
        "memory": {
            "name": "z",
            "driver": "a",
            "receiver": "b",
            "tau": 0.3,
            "center": 1.1,
        },
        "pathway_routes": [
            {"requirement_id": "direct", "path": ["u", "a"]},
            {"requirement_id": "memory", "path": ["a", "z", "b"]},
        ],
        "terms": {
            "a": [term("increment", ["w"], 0.4), term("level", ["u"], -0.5)],
            "b": [term("level", ["z"], 0.9), term("level", ["b"], -0.3)],
        },
    }
    truth = deepcopy(parent)
    truth["terms"]["a"][1]["coefficient"] = 0.5
    truth["terms"]["a"].append(term("square", ["v"], 0.3))
    rows = []
    for j in range(6):
        t = np.linspace(0, 4, 41 + j)
        if j % 2:
            t = t**1.1
        x = {
            "u": np.cos((1 + j) * t),
            "v": (j + 1) * np.sin(t + j),
            "w": np.sin(t * (j + 0.3)),
        }
        y = fc.forecast(truth, t, {"a": j / 3, "b": j - 2}, x)
        rows.append({"id": f"train_{j}", "time": t, "supplied": x, "targets": y})
    return parent, rows


def test_cross_fold_edits_and_exact_coupled_refit(training):
    parent, rows = training
    before = deepcopy(parent)
    kw = {"source": "u", "target": "a", "expected_sign": 1}
    edits = repair.nominate_repairs(parent, rows, **kw)
    assert repair.nominate_repairs(parent, rows[::-1], **kw) == edits
    assert len(edits) == 2
    addition = next(r for r in edits if r["added_term"])
    assert addition["added_term"] == {"kind": "square", "channels": ["v"]}
    np.testing.assert_allclose(addition["fold_source_gains"], [0.5, 0.5])
    removal = next(r for r in edits if r["removed_term"])
    assert removal["removed_term"] == {"kind": "increment", "channels": ["w"]}
    new = repair.fit_repair(parent, rows, added_term=addition["added_term"], **kw)
    assert new["terms"]["b"] == parent["terms"]["b"]
    assert new["pathway_routes"] == parent["pathway_routes"]
    assert new["memory"] == parent["memory"]
    assert new["id"] == fc._id(new) != fc._id(parent)
    assert parent == before
    np.testing.assert_allclose(
        [p["coefficient"] for p in new["terms"]["a"]], [0.4, 0.5, 0.3]
    )
    assert new["revision"]["mean_training_nmse"] < 1e-22
    assert new["revision"]["full_panel_rollouts"] == 5
    deleted = repair.fit_repair(
        parent, rows, removed_term=removal["removed_term"], **kw
    )
    assert [p["channels"] for p in deleted["terms"]["a"]] == [["u"]]


def test_bound_reoptimizes_free_terms_and_zero_can_remove_route(training):
    parent, rows = training
    kw = {
        "source": "u",
        "target": "a",
        "added_term": {"kind": "square", "channels": ["v"]},
    }
    free = repair.fit_repair(parent, rows, **kw, expected_sign=None)
    constrained = repair.fit_repair(parent, rows, **kw, expected_sign=-1)
    assert free["revision"]["source_gain"] == pytest.approx(0.5)
    assert constrained["revision"]["source_gain"] == 0.0
    assert free["id"] == constrained["id"]
    assert "u" not in fc.describe(constrained)["rhs_sources"]["a"]
    terms = constrained["terms"]["a"]
    optimal = constrained["revision"]["mean_training_nmse"]
    scales = fc._scales(rows, parent["targets"])
    for j in (0, 2):
        start = terms[j]["coefficient"]
        for delta in (-0.001, 0.001):
            terms[j]["coefficient"] = start + delta
            residual = repair._rollout_residual(constrained, rows, scales)
            assert residual @ residual > optimal
        terms[j]["coefficient"] = start


def test_unsupported_edits_boundaries_and_generated_feedback(training):
    parent, rows = training
    kw = {"source": "u", "target": "a", "expected_sign": 1}
    bad = [rows[0] | {"id": "val_000"}, *rows[1:]]
    for fn in (repair.nominate_repairs, repair.fit_repair):
        with pytest.raises(ValueError, match="training"):
            fn(parent, bad, **kw)
    with pytest.raises(ValueError, match="outside"):
        repair.fit_repair(
            parent, rows, **kw, added_term={"kind": "square", "channels": ["u"]}
        )
    with pytest.raises(ValueError, match="break"):
        repair.fit_repair(
            parent, rows, **kw, removed_term={"kind": "level", "channels": ["u"]}
        )
    with pytest.raises(ValueError, match="direction"):
        repair.fit_repair(parent, rows, source="u", target="a", expected_sign=0)
    parent["terms"]["a"].append(term("level", ["b"], 0.2))
    with pytest.raises(ValueError, match="generated state feedback"):
        repair.fit_repair(parent, rows, **kw)
    parent["terms"]["a"].pop()
    parent["terms"]["a"].append(term("increment", ["u"], 0.2))
    with pytest.raises(ValueError, match="parallel source"):
        repair.fit_repair(parent, rows, **kw)


def test_preserves_other_reserved_rate_edge_and_rejects_rank_deficiency(training):
    parent, rows = training
    parent["terms"]["a"].append(term("level", ["v"], 0.7))
    parent["pathway_routes"].append({"requirement_id": "second", "path": ["v", "a"]})
    kw = {"source": "u", "target": "a", "expected_sign": 1}
    with pytest.raises(ValueError, match="break"):
        repair.fit_repair(
            parent, rows, **kw, removed_term={"kind": "level", "channels": ["v"]}
        )
    for row in rows:
        row["supplied"]["v"] = row["supplied"]["u"]
    with pytest.raises(ValueError, match="Rank-deficient"):
        repair.fit_repair(parent, rows, **kw)


def test_automatic_omission_recovers_a_live_source_beside_a_correlated_auxiliary():
    parent = {
        "targets": ["y"],
        "supplied": ["u", "v"],
        "memory": None,
        "fitted": True,
        "terms": {"y": [term("level", ["u"], -1.0), term("increment", ["v"], 1.0)]},
        "pathway_routes": [{"requirement_id": "source", "path": ["u", "y"]}],
    }
    options = {"source": "u", "target": "y"}
    rows = []
    for j in range(4):
        t = np.linspace(0, 3, 21 + j)
        u = 1 + 0.3 * np.sin(t + j)
        delivered = np.r_[0.0, np.cumsum(np.diff(t) * (u[:-1] + u[1:]) / 2)]
        v = 2 * delivered + 0.1 * np.cos(t * (j + 1))
        supplied = {"u": u, "v": v}
        y = fc.forecast(parent, t, {"y": 1.0}, supplied)
        rows.append({"id": f"train_{j}", "time": t, "targets": y, "supplied": supplied})
    free = repair.fit_repair(parent, rows, expected_sign=None, **options)
    assert free["revision"]["source_gain"] == pytest.approx(-1.0)
    matched = repair.fit_repair(parent, rows, expected_sign=1, **options)
    assert matched["revision"]["source_gain"] == 0.0
    edits = repair.nominate_repairs(parent, rows, expected_sign=1, **options)
    removed = next(r["removed_term"] for r in edits if r["removed_term"])
    child = repair.fit_repair(
        parent, rows, expected_sign=1, removed_term=removed, **options
    )
    assert child["revision"]["source_gain"] > 0.5
    assert fc.describe(child)["rhs_sources"]["y"] == ["u"]
