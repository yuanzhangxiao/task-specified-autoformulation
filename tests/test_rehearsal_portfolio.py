"""Paired whole-event portfolio selection and safeguards."""

from copy import deepcopy

import pytest

from autoformalism.research.rehearsal_portfolio import select_portfolio


def _row(losses, features=None, complexity=1, **kwargs):
    if features is None:
        features = [{"peak": True}] * len(losses)
    return {
        "hypothesis": "Candidate equation",
        "valid": True,
        "complexity": complexity,
        "events": {
            f"train_{i:03d}": {"nmse": loss, "features": scores}
            for i, (loss, scores) in enumerate(zip(losses, features, strict=True))
        },
        **kwargs,
    }


def test_material_change_requires_two_paired_events_and_preserves_features():
    variants = {
        "small": _row([0.1, 0.1]),
        "poor": _row([0.13, 0.14]),
        "trade": _row([0.05, 0.05], [{"peak": False}, {"peak": True}]),
    }
    chosen = select_portfolio(variants)
    assert chosen["representative"] == "small"
    assert chosen["portfolio"] == ["small", "trade"]
    assert "poor" not in chosen["frontier"]
    assert chosen["summaries"]["trade"]["features_missed"] == 1
    by_pair = {(p["left"], p["right"]): p for p in chosen["pairs"]}
    assert by_pair["poor", "small"]["winner"] == "small"
    pair = by_pair["small", "trade"]
    assert pair["relation"] == "tradeoff"
    assert pair["improved_events"]["small"] == ["train_000"]
    assert pair["events"]["train_000"]["features_passed_only_by_left"] == ["peak"]
    assert pair["events"]["train_000"]["left_minus_right_nmse"] == pytest.approx(0.05)


def test_one_event_three_improvements_does_not_count_as_replication():
    common = {"peak": True, "late": True, "delay": None}
    result = select_portfolio(
        {
            "a": _row([0.11], [common]),
            "b": _row([0.15], [{**common, "peak": False, "late": False}]),
        }
    )
    assert result["portfolio"] == ["a", "b"]
    assert result["pairs"][0]["relation"] == "insufficient_replication"
    assert result["limited_event_count"]
    assert result["summaries"]["a"]["features_assessed"] == 2


def test_practical_boundary_is_inclusive_and_cap_uses_stable_order():
    rows = {
        "b": _row([0.12, 0.11], complexity=3),
        "a": _row([0.11, 0.12], complexity=3),
        "c": _row([0.12, 0.115], complexity=1),
    }
    a = select_portfolio(rows, limit=2)
    b = select_portfolio(dict(reversed(rows.items())), limit=2)
    assert a == b
    assert a["representative"] == "a"
    assert a["portfolio"] == ["a", "b"]
    assert a["truncated"] == ["c"] and a["status"] == "truncated"
    assert a["frontier"] == ["a", "b", "c"]
    assert all(p["relation"] == "within_margin_on_assessed_scores" for p in a["pairs"])


def test_collapse_only_explicit_aliases_and_report_hard_exclusions():
    rows = {
        "a": _row([0.1, 0.1], realization="one"),
        "b": _row([0.1, 0.1], realization="one"),
        "c": _row([0.1, 0.1]),
        "bad": {"valid": False, "reason": "negative concentration"},
    }
    result = select_portfolio(rows)
    assert result["portfolio"] == ["a", "c"]
    assert result["aliases"] == {"b": "a"}
    assert result["reasons"]["bad"] == "negative concentration"
    assert not result["limited_event_count"]


@pytest.mark.parametrize(
    ("candidates", "status"),
    [
        ({}, "no_valid_model"),
        ({"bad": {"valid": False}}, "no_valid_model"),
        ({"empty": _row([])}, "no_training_evidence"),
    ],
)
def test_abstains_without_eligible_evidence(candidates, status):
    result = select_portfolio(candidates)
    assert result["representative"] is None
    assert result["portfolio"] == [] and result["status"] == status


@pytest.mark.parametrize(
    ("event_key", "replacement", "message"),
    [
        ("nmse", float("nan"), "finite"),
        ("nmse", -1, "nonnegative"),
        ("nmse", True, "finite"),
        ("features", {"peak": 1}, "boolean"),
        ("features", {"peak": None}, "applicability"),
        ("features", {"other": True}, "applicability"),
    ],
)
def test_evidence_requires_aligned_applicability_and_finite_metrics(
    event_key, replacement, message
):
    first = _row([1, 2])
    altered = deepcopy(first)
    altered["events"]["train_000"][event_key] = replacement
    with pytest.raises(ValueError, match=message):
        select_portfolio({"a": first, "b": altered})


def test_rejects_asymmetric_selection_events_and_non_training_names():
    with pytest.raises(ValueError, match="same events"):
        select_portfolio({"a": _row([1]), "b": _row([1, 2])})
    case = _row([1])
    case["events"]["val_000"] = case["events"].pop("train_000")
    with pytest.raises(ValueError, match="train_"):
        select_portfolio({"a": case})


def test_submargin_losses_accumulating_to_worse_mean_block_dominance():
    a = [0.98, 0.98] + [1.009] * 8
    b = [1.0] * len(a)
    result = select_portfolio({"a": _row(a), "b": _row(b)})
    assert result["pairs"][0]["relation"] == "aggregate_tradeoff"
    assert result["portfolio"] == ["b", "a"]
