"""A fit is a suggestion, and a conditional deduction has a specific endpoint."""

import pytest

from scripts import report_blind_pathways as report


def _probe(name, status, contradicted=False):
    return {
        "driver": "u",
        "target": name,
        "evidence": {
            "excluded": {"independent": {"events": ["a", "b"]}} if contradicted else {}
        },
        "decision": {"forecast_status": status},
    }


def test_endpoint_and_direction_of_the_flip():
    spec = {"inputs": {"u": "required"}}
    probes = [_probe("a", "inadequate_family", True), _probe("b", "prefer_omission")]
    (generic,) = report.score("case", spec, probes)
    assert generic["action"] == "replace_prohibition"
    assert generic["proposed"] == "required"
    assert generic["witness_targets"] == ["a"]
    assert generic["agreement"] and generic["unperturbed_action"] == "support"
    (named,) = report.score(
        "case", spec | {"m1": {"driver": "u", "endpoint": "b"}}, probes
    )
    assert named["action"] == "defer"
    assert named["agreement"] is False and named["confidence"] == "numerical_support"
    assert named["witness_targets"] == []
    assert spec["inputs"]["u"] == "required"


def test_forecast_never_overrides_clause_and_abstention_scores_nothing():
    spec = {"inputs": {"u": "forbidden"}}
    (advice,) = report.score("example", spec, [_probe("v", "prefer_omission")])
    assert advice["agreement"] is True
    assert advice["original"] == advice["proposed"] == "required"
    assert advice["unperturbed_action"] == "defer"
    (quiet,) = report.score(
        "example", spec, [_probe("v", "confounded"), _probe("z", "prefer_omission")]
    )
    assert quiet["agreement"] is None and quiet["confidence"] == "unresolved"
    with pytest.raises(ValueError, match="endpoint"):
        report.revise(spec["inputs"], [])
    with pytest.raises(ValueError, match="binary"):
        report.revise({"u": "unknown"}, [])


def test_specific_fit_must_reproduce_the_differences():
    probe = _probe("a", "support_response", True)
    probe["decision"].update(
        preferred=["direct"], revise_direction=[], revise_scalar="unresolved"
    )
    probe["alternatives"] = {
        "direct": {
            "all": {"direct": [0, 1]},
            "omitted_nmse": 0.01,
            "witness_checks": [{"within_bound": False, "same_sign": True}],
        }
    }

    def audit():
        return report.audit_probe(probe, ["u"], {"u": "input", "a": "output"})

    assert audit()["supported_contrasts"] == []
    assert audit()["relaxations"]["forbid_response"] == "require_response"
    probe["alternatives"]["direct"]["witness_checks"][0]["within_bound"] = True
    assert audit()["supported_contrasts"] == ["direct"]
    probe["alternatives"]["direct"]["witness_checks"] = []
    assert audit()["supported_contrasts"] == []


def test_unlocked_artifacts_are_rejected(tmp_path):
    report.sealed_write(tmp_path / "review.json", {"lock": "bad", "frozen": "bad"})
    for file in ("decisions", "frozen"):
        report.sealed_write(tmp_path / f"{file}.json", {"value": 1})
    with pytest.raises(ValueError, match="Unverified"):
        report.transfer_audit(tmp_path)
    with pytest.raises(ValueError, match="differ"):
        report.public_audit(tmp_path)


def test_order_scores_are_distinct_from_which_family_won():
    item = {
        "truth": {"form": "mediated", "b": 0, "c": -1, "pole": 2},
        "expected": "mediated",
        "decision": {"revise_direction": ["nondecreasing"]},
    }
    assert report.direction_control(item)
    assert not report.direction_control(item | {"expected": "abstain"})
    item["decision"]["revise_direction"].append("nonincreasing")
    assert not report.direction_control(item)
    assert report.direction_control(item | {"truth": {"form": "both"}})
