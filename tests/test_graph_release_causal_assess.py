"""General noise-conditional checks on unsearched graph classes."""

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import assessment, language
from scripts.graph_release import causal_assess as audit
from scripts.graph_release.topology import Fact
from tests.test_graph_release_construct import PROMPT, records
from tests.test_graph_release_flow_search import simulated


def controlled():
    rows = records(n=8)
    for row in rows:
        row["inputs"]["v"] = [0.0] * 17
    return rows


def test_pooled_null_pairs_do_not_triple_count_differences():
    rows = controlled()
    e = audit.EqualityEnvelope([inputs(x) for x in rows], {"y": 0.2})
    obs = audit._values([r["targets"] for r in rows], {"y": 0.2})
    assert e.upper(frozenset(), obs)["equalities"] == 0
    cut = audit.closed({Fact("u", "y")})
    result = e.upper(cut, obs)
    assert result["equalities"] == 16 * 7
    wanted = -0.5 * np.sum((obs.reshape(8, 16) - obs.reshape(8, 16).mean(axis=0)) ** 2)
    assert result["log_upper"] == pytest.approx(wanted)


def test_unseen_families_challenged_with_one_predictive_density():
    rows = controlled()
    text = PROMPT + " u must affect y. v cannot affect y. Gaussian SD for y = .01."
    c = language.interpret(text, rows)
    # Fixed test vectors stand in for a pre-registered predictive law.
    mu = [{"y": (2.0 + 0.6 * np.array(r["inputs"]["u"])).tolist()} for r in rows]
    f = audit.issue({"fitted": {}}, [inputs(r) for r in rows], c)
    f["members"]["signal"] = {
        "cost": 3,
        "support": [("u", "y", "path")],
        "prediction": mu,
    }
    s = audit.probabilities(c, rows, f)
    yes = s["statements"]["y/required_1"]
    assert yes["posterior_named"] > 0.99
    assert yes["scientific_disposition"] == "required_disjunctions_supported"
    no = s["statements"]["y/forbidden_v"]
    assert no["posterior_named"] is None
    assert no["scientific_disposition"] == "unresolved"
    # A compound statement also contains an unidentifiable negative clause.
    assert s["statements"]["joint"]["scientific_disposition"] == "unresolved"
    c = language.interpret(
        PROMPT + " u cannot influence y. Gaussian SD for y = .01.", rows
    )
    contra = audit.probabilities(c, rows, f)["statements"]["joint"]
    assert contra["scientific_disposition"] == "prohibition_contradicted"
    assert contra["posterior_named"] < 1.0e-10


def test_same_measurement_with_different_initials_is_not_a_witness():
    rows = controlled()
    for i, r in enumerate(rows):
        r["targets"]["y"][0] = 1.0 + i
    e = audit.EqualityEnvelope([inputs(x) for x in rows], {"y": 0.2})
    groups = e.partition(audit.closed({Fact("u", "y")}))
    assert len(groups) == len(set(groups))


def test_fitted_models_and_evidence_split(tmp_path, monkeypatch):
    rows = simulated()
    for r in rows:
        r["inputs"]["v"] = [0.0] * 17
        v = 2.0
        r["targets"]["y"] = [v]
        for u in r["inputs"]["u"][:-1]:
            v = 2.0 + u + (v - 2.0 - u) * np.exp(-4.0 / 16)
            r["targets"]["y"].append(float(v))
    c = language.interpret(
        PROMPT + " u cannot affect y. Gaussian SD for y = 0.01.", rows
    )
    result = audit.audit(tmp_path, c, rows)
    assert len(result["named"]) > 1
    assert set(result["fit_ids"]) == {
        r["trajectory_id"] for r in assessment.split(rows)[0]
    }
    assert (
        result["statements"]["joint"]["scientific_disposition"]
        == "prohibition_contradicted"
    )
    monkeypatch.setattr(audit, "train_bank", lambda *_: pytest.fail("refitted"))
    assert audit.audit(tmp_path, c, rows) == result
    rows[0]["targets"]["y"][-1] += 1
    with pytest.raises(ValueError, match="frozen"):
        audit.audit(tmp_path, c, rows)
