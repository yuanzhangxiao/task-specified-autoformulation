"""Structural controls supplement, never replace, the original criteria."""

import pytest

from scripts.cross_response import audit, controls, measure, policy, strict, structure


def setup():
    m, rows, _ = controls.fixture(0.0)
    r, c = audit.baseline(m, rows)
    r["curves"] = list(c.values())
    pair = measure.priorities(r)[0]
    keys = structure.isolated(m, rows, pair["target"])
    return m, rows, r, c, pair, keys


def test_exact_projection_and_protected_fallback():
    m, rows, r, c, p, keys = setup()

    def fake(m, rows, *, slot, max_evaluations):
        return {
            "status": "fitted",
            "model": policy._project(m, rows, c, r, p)["model"],
            "evaluations": 1,
        }

    result = strict.refit(m, rows, r, p, keys, 0, fake)
    assert result["record"]["audit"]["eligible"]
    item = {
        "parent": "abc",
        "public": "123",
        "experiment": {"diagnostic": {"primary": p}, "slots": []},
    }
    second = {"parent": "abc", "public": "123", "primary": p, "attempts": [result]}
    winners = strict.compare(m, item, second)
    assert winners["strict"] == winners["restricted"] and winners["existing"] is None
    with pytest.raises(ValueError, match="Mismatched"):
        strict.compare(m, item, second | {"public": "other"})
    with pytest.raises(ValueError, match="Witness"):
        strict.compare(m, item, second | {"primary": None})


def test_solver_cannot_modify_protected_parameter():
    m, rows, r, _, p, keys = setup()

    def bad(m, *args, **kwargs):
        changed = structure.bind(
            m, m["spec"], m["fit"]["parameters"] | {"j": 0.9}, "invalid"
        )
        return {"status": "fitted", "model": changed, "evaluations": 1}

    with pytest.raises(ValueError, match="Unauthorized"):
        strict.refit(m, rows, r, p, keys, 0, bad)


def test_no_witness_keeps_both_rules_at_parent():
    item = {"parent": "abc", "public": "123", "experiment": {"decision": "abstained"}}
    assert set(strict.compare(None, item, item).values()) == {None}
